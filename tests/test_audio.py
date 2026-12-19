import io
import json

from remember.audio import Graph, capture_command, iter_dumps


def node(oid, name, media_class, state="running", **props):
    return {
        "id": oid,
        "type": "PipeWire:Interface:Node",
        "info": {"state": state, "props": {"node.name": name, "media.class": media_class, **props}},
    }


def link(oid, source, dest):
    return {"id": oid, "type": "PipeWire:Interface:Link", "info": {"output-node-id": source, "input-node-id": dest}}


def gone(oid):
    return {"id": oid, "info": None}


def graph(*objs):
    g = Graph()
    g.update(list(objs))
    return g


def test_captured_device_follows_links():
    g = graph(
        node(1, "fone", "Audio/Sink", **{"node.description": "Fone"}),
        node(2, "caixa", "Audio/Sink"),
        node(9, "cap-mon", "Stream/Input/Audio"),
        link(20, 1, 9),
    )
    assert g.captured_by("cap-mon").description == "Fone"
    g.update([gone(20), link(21, 2, 9)])
    assert g.captured_by("cap-mon").name == "caixa"
    g.update([gone(21)])
    assert g.captured_by("cap-mon") is None


def test_link_to_removed_device_is_no_device():
    g = graph(node(1, "fone", "Audio/Sink"), node(9, "cap", "Stream/Input/Audio"), link(20, 1, 9), gone(1))
    assert g.captured_by("cap") is None


def test_reused_id_replaces_old_object():
    g = graph(node(1, "fone", "Audio/Sink"), link(1, 5, 6))
    assert g.devices() == []
    assert g.links == {1: (5, 6)}


def test_screen_share_ignores_cameras_and_idle_nodes():
    assert not graph(node(1, "cam", "Video/Source", **{"api.v4l2.path": "/dev/video0"})).screen_shared()
    assert not graph(node(1, "cam", "Video/Source", **{"device.api": "libcamera"})).screen_shared()
    assert not graph(node(1, "gnome-shell", "Video/Source", state="suspended")).screen_shared()
    assert graph(node(1, "gnome-shell", "Video/Source")).screen_shared()


def test_default_devices_come_from_metadata():
    entry = {"key": "default.audio.sink", "value": {"name": "fone"}}
    obj = {"id": 3, "type": "PipeWire:Interface:Metadata", "props": {"metadata.name": "default"}, "metadata": [entry]}
    assert graph(obj).defaults == {"default.audio.sink": "fone"}


def test_iter_dumps_splits_monitor_stream():
    docs = [[{"id": 1, "x": [1, 2]}], [], [{"id": 2, "info": None}]]
    stream = io.BytesIO("".join(json.dumps(d, indent=2) + "\n" for d in docs if d).encode())
    assert list(iter_dumps(stream)) == [docs[0], docs[2]]


def props_of(cmd):
    return json.loads(cmd[cmd.index("-P") + 1])


def test_capture_command():
    client = props_of(capture_command("cliente", "auto", "app"))
    assert client["stream.capture.sink"] is True
    assert "node.dont-fallback" not in client
    mic = props_of(capture_command("voce", "meu-mic", "app"))
    assert "stream.capture.sink" not in mic
    assert mic["node.dont-fallback"] is True  # dispositivo fixado nunca é trocado por outro
