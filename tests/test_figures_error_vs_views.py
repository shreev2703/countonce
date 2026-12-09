import json

from bench.figures import fig_error_vs_views

HEAD = "dataset,method,k,metric,estimate,low,high,n,protocol,git_commit,git_dirty,timestamp_utc\n"


def test_error_vs_views_writes_png_and_json_with_empty_panel(tmp_path):
    csv = tmp_path / "s.csv"
    csv.write_text(
        HEAD
        + "fuji_sfm,countonce_v2,3,mae,10.0,5.0,15.0,8,p,c,false,t\n"
        + "fuji_sfm,countonce_v2,5,mae,8.0,4.0,12.0,8,p,c,false,t\n"
        + "fuji_sfm,sum,3,mae,30.0,20.0,40.0,8,p,c,false,t\n"
        + "fuji_sfm,countonce_v2,3,mape,0.1,0.1,0.1,8,p,c,false,t\n"
    )
    png = fig_error_vs_views(csv, tmp_path / "f.png", tmp_path / "f.json")
    assert png is not None and png.stat().st_size > 0
    data = json.loads((tmp_path / "f.json").read_text())
    fuji, fruit = data["panels"]
    assert len(fuji["points"]) == 3 and fruit["points"] == []


def test_error_vs_views_missing_data_gives_empty_json_and_no_png(tmp_path):
    png = fig_error_vs_views(tmp_path / "none.csv", tmp_path / "f.png", tmp_path / "f.json")
    assert png is None and not (tmp_path / "f.png").exists()
    assert all(p["points"] == [] for p in json.loads((tmp_path / "f.json").read_text())["panels"])
