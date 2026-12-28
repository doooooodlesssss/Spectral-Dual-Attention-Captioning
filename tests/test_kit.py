import json

import numpy as np
import pytest
import torch

from captioning import config as C
from captioning import data as D
from captioning import report
from captioning.extract import apply_pca, fit_pca, pick_objects
from captioning.model import Captioner, DCTFusion, FFTLayer, cover_mask, dct_matrix
from captioning.score import mean_spice
from captioning.train import epoch_plan, learning_rate


def photo(n=4):
    torch.manual_seed(3)
    objects = torch.zeros(n, C.MAX_OBJECTS, C.OBJECT_DIM)
    objects[0, 0] = torch.tensor([.25, .25, .3, .3, .9, 0])
    objects[1, :2] = torch.tensor([[.5, .5, 1, 1, .8, 17], [.9, .1, .1, .1, .5, 79]])
    return torch.randn(n, 100, C.PCA_DIM), objects  # photos 2 and 3 have no objects


def rows(ids, captions=("a cat sits",)):
    return [{"id": i, "captions": list(captions)} for i in ids]


# ---- frequency parts ----

def test_dct_inverts_and_puts_flat_grids_in_the_lowest_frequency():
    d = dct_matrix()
    assert torch.allclose(d @ d.T, torch.eye(10), atol=1e-6)
    flat = d @ torch.ones(10, 10) @ d.T
    assert flat[0, 0] == pytest.approx(10) and flat.abs().sum() == pytest.approx(10, abs=1e-4)


def test_keep_ratio():
    assert C.kept_frequencies(C.KEEP_RATIO) == 3
    assert [C.kept_frequencies(k / 10) for k in range(1, 11)] == list(range(1, 11))


def test_dct_fusion():
    fuse, (scene, _) = DCTFusion(), photo()
    none = torch.zeros_like(scene)
    assert torch.allclose(fuse(scene, none, 1.0), scene, atol=1e-5)
    # a flat grid gives the same answer as plain fusion
    s, o = scene[:, :1].expand(-1, 100, -1), scene[:, 1:2].expand(-1, 100, -1)
    assert torch.allclose(fuse(s, o, .25), s + s * o, atol=1e-4)
    # only the lowest 3 x 3 coefficients survive
    d = dct_matrix()
    y = torch.einsum("ui,vj,bijd->buvd", d, d, fuse(scene, none, .25).view(-1, 10, 10, 256))
    assert y[:, 3:].abs().max() < 1e-4 and y[:, :, 3:].abs().max() < 1e-4
    assert y[:, :3, :3].abs().max() > .1


def test_fft_layer_runs_across_the_grid():
    layer, (x, _) = FFTLayer(), photo()
    assert torch.allclose(layer(x), x, atol=1e-5)  # starts as "change nothing"
    with torch.no_grad():
        layer.weight.normal_()
    a, bump = layer(x), x.clone()
    bump[0, 0, 5] += 1
    changed = (layer(bump) - a).abs() > 1e-6
    assert changed[0, :, 5].float().mean() > .9      # one cell reaches the whole grid
    assert not changed[0, :, :5].any() and not changed[1:].any()  # but not other channels
    # a shifted photo gives a shifted answer, so it really is a 2D transform
    g = x.view(-1, 10, 10, 256)
    shifted = layer(g.roll((2, 3), (1, 2)).reshape(x.shape)).view_as(g)
    assert torch.allclose(shifted, a.view_as(g).roll((2, 3), (1, 2)), atol=1e-4)


# ---- model ----

def test_boxes_land_on_the_right_cells():
    o = torch.zeros(1, 3, 6)
    o[0, 0] = torch.tensor([.25, .55, .1, .1, .9, 0])   # columns 2, rows 5
    o[0, 1] = torch.tensor([1.2, -.2, .1, .1, .9, 0])   # off the photo: nearest corner
    m = cover_mask(o).view(3, 10, 10)
    assert m[0, 5, 2] == 1 and m[0].sum() <= 9 and m[0, 2, 5] == 0
    assert m[1].sum() == 1 and m[1, 0, 9] == 1
    assert m[2].sum() == 0                              # empty row covers nothing


@pytest.mark.parametrize("version", C.VERSIONS)
def test_every_parameter_learns(version):
    scene, objects = photo()
    model = Captioner(30, version)
    out = model(scene, objects, torch.randint(4, 30, (4, 7)))
    assert out.shape == (4, 6, 30)
    out.logsumexp(-1).sum().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name


def test_versions_differ_only_in_frequency_parts():
    def build(v):
        torch.manual_seed(0)
        return Captioner(30, v)
    plain, fft, full = map(build, C.VERSIONS)
    for k, v in plain.state_dict().items():
        assert torch.equal(v, fft.state_dict()[k]) and torch.equal(v, full.state_dict()[k])
    assert set(fft.state_dict()) - set(plain.state_dict()) == {"fft.weight"}
    assert set(full.state_dict()) == set(fft.state_dict())


def test_pooling_is_not_a_plain_sum():
    """A sum would see only the zero frequency, and the DCT cut would do nothing."""
    scene, objects = photo()
    model = Captioner(30, "full").eval()
    shared, state = model.encode(scene, objects)
    model.keep = .1
    a, _ = model.look(shared, state)
    model.keep = 1.0
    b, weights = model.look(shared, state)
    assert not torch.allclose(a, b, atol=1e-3)
    assert torch.allclose(weights.sum(1), torch.ones(4))


def test_beam_search():
    scene, objects = photo()
    model = Captioner(30, "full")
    seqs = model.caption(scene, objects)
    assert len(seqs) == 4 and all(len(s) <= C.MAX_WORDS for s in seqs)
    assert all(w > 2 and w != 3 for s in seqs for w in s)
    alone = [model.caption(scene[i:i + 1], objects[i:i + 1])[0] for i in range(4)]
    assert alone == seqs  # photos in a batch don't affect each other
    # width 1 is greedy search
    photo_, state = model.encode(scene[:1], objects[:1])
    word, greedy = torch.tensor([1]), []
    for _ in range(C.MAX_WORDS):
        logits, state, _ = model.step(photo_, state, word)
        logits[:, [0, 1, 3]] = -1e9
        word = logits.argmax(-1)
        if word.item() == 2:
            break
        greedy.append(word.item())
    assert model.caption(scene[:1], objects[:1], width=1)[0] == greedy


# ---- data and features ----

def test_photo_choice_is_fixed_and_overlap_stops_the_run():
    pool = rows(range(100))
    assert D.choose(pool, 10) == D.choose(pool[::-1], 10)
    D.check_no_overlap({"train": rows([1, 2]), "test": rows([3])})
    with pytest.raises(RuntimeError, match="both"):
        D.check_no_overlap({"train": rows([1, 2]), "test": rows([2])})


def test_vocabulary_and_encoding():
    vocab = D.build_vocab(rows(range(5), ["A cat!"]) + rows([9], ["rare word"]))
    assert vocab == D.SPECIAL + ["a", "cat"]
    index = {w: i for i, w in enumerate(vocab)}
    assert D.encode("A rare cat.", index) == [1, 4, 3, 5, 2]
    assert len(D.encode("cat " * 50, index)) == C.MAX_WORDS + 2


def test_same_order_for_every_version():
    a, b = epoch_plan([5] * 50, 1, 3), epoch_plan([5] * 50, 1, 3)
    assert all((x == y).all() for x, y in zip(a, b))
    assert (epoch_plan([5] * 50, 2, 3)[0] != a[0]).any()
    assert a[1].min() >= 0 and a[1].max() <= 4 and sorted(a[0]) == list(range(50))
    assert learning_rate(0, 10) == C.LEARNING_RATE and learning_rate(10, 10) == 0


def test_pca_matches_svd():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 12)) @ rng.normal(size=(12, 12)) + 3
    pca = fit_pca([x[:200], x[200:]], dim=4)
    _, s, vt = np.linalg.svd(x - x.mean(0), full_matrices=False)
    assert np.allclose(np.abs(vt[:4] @ pca["components"]), np.eye(4), atol=1e-4)
    assert pca["explained"] == pytest.approx((s[:4] ** 2).sum() / (s ** 2).sum(), rel=1e-4)
    y = apply_pca(x, pca)
    assert y.shape == (500, 4) and (y ** 2).mean() == pytest.approx(1, abs=.02)


def test_yolo_rows_become_objects():
    raw = np.zeros((5, 85), "float32")
    raw[0, :5], raw[0, 5 + 3] = [.5, .5, .2, .2, 1], .6
    raw[1, :5], raw[1, 5 + 3] = [.51, .5, .2, .2, 1], .9   # same object, more certain
    raw[2, :5], raw[2, 5 + 7] = [.5, .5, .2, .2, 1], .5    # same place, other class
    raw[3, :5], raw[3, 5 + 1] = [.1, .1, .1, .1, 1], .2    # too uncertain
    out = pick_objects(raw)
    assert out.shape == (10, 6) and (out[:, 4] > 0).sum() == 2
    assert out[0] == pytest.approx([.51, .5, .2, .2, .9, 3]) and out[1, 5] == 7


@pytest.fixture
def tiny_training(tmp_path, monkeypatch):
    from captioning import train
    rng = np.random.default_rng(0)
    texts = ["a cat on a mat", "a dog in a park", "two cats in a park"]
    splits = {name: rows(range(a, b), texts) for name, a, b in
              (("train", 0, 70), ("val", 70, 75), ("test", 75, 80))}
    (tmp_path / "photos.json").write_text(json.dumps(splits))
    (tmp_path / "vocab.json").write_text(json.dumps(D.build_vocab(splits["train"])))
    objects = np.zeros((80, 10, 6), "float32")
    objects[:, 0] = [.5, .5, .5, .5, .9, 3]
    np.savez(tmp_path / "shard_00_of_01.npz", ids=np.arange(80), objects=objects,
             scene=rng.normal(size=(80, 100, C.PCA_DIM)).astype("float16"))
    monkeypatch.setattr(train, "score_run", lambda *a: {})

    def run(out, *more):
        monkeypatch.setattr("sys.argv", ["train", "--version", "full", "--seed", "1", "--data",
                            str(tmp_path), "--features", str(tmp_path), "--epochs", "3",
                            "--out", str(tmp_path / out), *more])
        train.main()
    return run


def test_stopping_and_continuing_changes_nothing(tiny_training, tmp_path):
    run = tiny_training
    run("whole")
    for _ in range(2):
        with pytest.raises(SystemExit):
            run("parts", "--max-minutes", "0")
    run("parts", "--max-minutes", "0")
    whole, parts = tmp_path / "whole/full_seed1", tmp_path / "parts/full_seed1"
    for name in ("log.json", "captions.json", "run.json"):
        assert (whole / name).read_text() == (parts / name).read_text()
    a, b = (torch.load(d / "last.pt", weights_only=False)["model"] for d in (whole, parts))
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_keep_setting_is_used_everywhere(tiny_training, tmp_path, monkeypatch):
    seen = []
    fusion = DCTFusion.forward
    monkeypatch.setattr(DCTFusion, "forward",
                        lambda self, a, b, keep: seen.append((self.training, keep)) or fusion(self, a, b, keep))
    tiny_training("keep", "--keep", "0.7")
    assert set(seen) == {(True, .7), (False, .7)}
    assert json.loads((tmp_path / "keep/full_keep7_seed1/run.json").read_text())["keep_ratio"] == .7
    seen.clear()
    tiny_training("usual")
    assert set(seen) == {(True, .25), (False, .25)}
    assert "keep_ratio" not in json.loads((tmp_path / "usual/full_seed1/run.json").read_text())


# ---- scores and report ----

def test_spice_counts_unscored_photos_as_zero(capsys):
    assert mean_spice([.2, .4]) == pytest.approx(.3) and not capsys.readouterr().out
    assert mean_spice([.2, None, float("nan"), "NaN"]) == pytest.approx(.05)
    assert "3 of 4" in capsys.readouterr().out


def fake_results(folder, gain):
    base = np.random.default_rng(0).random(200)
    for v in C.VERSIONS:
        for s in C.SEEDS:
            each = base + (gain[s] if v == "full" else 0)
            d = folder / f"{v}_seed{s}"
            d.mkdir(parents=True)
            scores = {m: .1 for m in report.METRICS} | {"CIDEr": each.mean()}
            (d / "scores.json").write_text(json.dumps(
                {"version": v, "seed": s, "random_keep": False, "epochs": 20, "best_pass": 9,
                 "images": 200, "scores": scores}))
            (d / "cider_per_photo.json").write_text(json.dumps(dict(enumerate(each))))
    return report.build(report.load_runs(folder, 200), 200)


def test_report_says_better_only_when_every_seed_agrees(tmp_path):
    def verdict(name, gain):
        return fake_results(tmp_path / name, gain)[1]["comparisons"][1]["verdict"]
    assert verdict("a", [.1, .1, .1]) == "better"
    assert verdict("b", [.2, .2, -.01]) == "no clear difference"
    assert verdict("c", [-.1, -.1, -.1]) == "worse"
    assert verdict("d", [0, 0, 0]) == "no clear difference"


def test_report_repeats_exactly_and_refuses_partial_runs(tmp_path):
    first = fake_results(tmp_path, [.1, .1, .1])[0]
    assert report.build(report.load_runs(tmp_path, 200), 200)[0] == first
    with pytest.raises(RuntimeError, match="not 5000"):
        report.load_runs(tmp_path, 5000)


def test_followup_compares_the_right_runs(tmp_path):
    from captioning import followup
    base = np.random.default_rng(0).random(200)
    gains = {"fft": 0, "full": -.1, "full_keep5": -.05, "full_keep7": 0, "full_keep10": 0}
    for name, gain in gains.items():
        for s in C.SEEDS:
            d = tmp_path / f"{name}_seed{s}"
            d.mkdir()
            info = {"version": name[:4].rstrip("_"), "seed": s, "random_keep": False, "images": 200,
                    "scores": {m: .1 for m in report.METRICS}}
            if "keep" in name:
                info["keep_ratio"] = int(name[9:]) / 10
            (d / "scores.json").write_text(json.dumps(info))
            (d / "cider_per_photo.json").write_text(json.dumps(dict(enumerate(base + gain))))
    pairs = followup.build(followup.load_runs(tmp_path, 200), 200)[1]["comparisons"]
    assert [round(p["change"], 3) for p in pairs] == [0, -.1, -.05, 0]
    assert [p["verdict"] for p in pairs] == ["no clear difference", "worse", "worse", "no clear difference"]
    (tmp_path / "full_keep5_seed0/scores.json").write_text(
        (tmp_path / "full_keep7_seed0/scores.json").read_text())
    with pytest.raises(RuntimeError, match="another keep ratio"):
        followup.load_runs(tmp_path, 200)


def test_demo_looks_match_the_caption():
    from captioning.demo import caption_all, pack
    torch.manual_seed(0)
    vocab = ["<pad>", "<start>", "<end>", "<unk>", "a", "cat", "sits", "here"]
    model = Captioner(len(vocab), "full")
    scene, objects = torch.randn(1, 100, C.PCA_DIM), torch.zeros(1, C.MAX_OBJECTS, C.OBJECT_DIM)
    settings = caption_all(model, scene, objects, vocab)
    assert len(settings) == 10
    for s in settings:
        assert len(s["looks"]) == len(s["words"])
        assert all(len(row) == 100 for row in s["looks"])
    assert pack(torch.tensor([[0.0, 0.5], [1.0, 0.25]])) == ["0i", "z9"]


def test_readme_and_demo_page_show_the_saved_results():
    from pathlib import Path
    root = Path(__file__).parents[1]
    readme = (root / "README.md").read_text().splitlines()
    for name, start, n_lines in (("RESULTS", "| Version | BLEU-1", 5), ("RESULTS", "| Comparison", 5),
                                 ("FOLLOWUP", "| DCT freq", 7), ("FOLLOWUP", "| Question", 6)):
        results = (root / f"results/{name}.md").read_text().splitlines()
        i = next(n for n, line in enumerate(results) if line.startswith(start))
        assert all(line in readme for line in results[i:i + n_lines])
    assert (root / "docs/results.json").read_bytes() == (root / "results/summary.json").read_bytes()
    assert (root / "docs/followup.json").read_bytes() == (root / "results/followup.json").read_bytes()
