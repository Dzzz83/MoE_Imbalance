from pathlib import Path

from pipeline.config_paths import config_path


def test_original_cli_paths_select_grouped_recipes(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    recipes = list(Path("configs").glob("*/*.json"))
    assert recipes
    for recipe in recipes:
        original = Path("configs") / recipe.name
        assert config_path(original).samefile(recipe)
        assert config_path(recipe) == recipe
        assert config_path(original.absolute()).samefile(recipe)


def test_explicit_and_unrelated_config_paths_are_preserved(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    grouped = Path("configs/baseline/baseline.json")
    grouped.parent.mkdir(parents=True)
    grouped.write_text("{}")
    explicit = Path("configs/baseline.json")
    explicit.write_text('{"seed": 1}')
    assert config_path(explicit) == explicit
    unrelated = Path("elsewhere/baseline.json")
    assert config_path(unrelated) == unrelated
