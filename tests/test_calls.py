from fastapi.testclient import TestClient

from app.main import create_app
from tests.test_app import run_index


def test_python_graph_directions_and_deleted_edges(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    (root / "targets.py").write_text(
        "def render_card():\n    return 'card'\n", encoding="utf-8"
    )
    (root / "view.py").write_text(
        "from targets import render_card as render\n\n"
        "def view(dynamic):\n    render()\n    dynamic()\n    view(dynamic)\n",
        encoding="utf-8",
    )

    with TestClient(create_app(root, tmp_path / "data")) as client:
        run_index(client)
        response = client.get("/api/calls", params={"path": "view.py", "line": 3, "direction": "out"})
        assert response.status_code == 200, response.text
        outgoing = response.json()
        assert outgoing["node"]["name"].endswith("view")
        edges = {edge["line"]: edge for edge in outgoing["edges"]}
        assert edges[4]["node"]["path"] == "targets.py"
        assert edges[5]["node"] is None
        assert edges[6]["node"]["id"] == outgoing["node"]["id"]

        target = edges[4]["node"]["id"]
        response = client.get("/api/calls", params={"id": target, "direction": "in"})
        assert response.status_code == 200, response.text
        edge, = response.json()["edges"]
        assert (edge["path"], edge["line"], edge["node"]["id"]) == ("view.py", 4, outgoing["node"]["id"])

        (root / "view.py").unlink()
        run_index(client)
        assert client.get("/api/calls", params={"id": target, "direction": "in"}).json()["edges"] == []
