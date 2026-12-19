import pytest

import flask


def test_empty_name_raises_value_error():
    with pytest.raises(ValueError):
        flask.Blueprint("", __name__)


def test_empty_name_as_keyword_raises_value_error():
    with pytest.raises(ValueError):
        flask.Blueprint(name="", import_name=__name__)


def test_empty_name_with_url_prefix_raises_value_error():
    with pytest.raises(ValueError):
        flask.Blueprint("", __name__, url_prefix="/frontend")


def test_empty_name_with_folders_raises_value_error():
    with pytest.raises(ValueError):
        flask.Blueprint(
            "",
            __name__,
            static_folder="static",
            template_folder="templates",
        )


def test_empty_name_in_subclass_raises_value_error():
    class MyBlueprint(flask.Blueprint):
        pass

    with pytest.raises(ValueError):
        MyBlueprint("", __name__)


def test_non_empty_name_is_accepted():
    bp = flask.Blueprint("frontend", __name__)
    assert bp.name == "frontend"


def test_single_character_name_is_accepted():
    bp = flask.Blueprint("a", __name__)
    assert bp.name == "a"


def test_dotted_name_still_rejected():
    with pytest.raises(ValueError):
        flask.Blueprint("app.ui", __name__)


def test_valid_blueprint_registers_and_serves():
    app = flask.Flask(__name__)
    bp = flask.Blueprint("frontend", __name__, url_prefix="/front")

    @bp.route("/")
    def index():
        return "front"

    app.register_blueprint(bp)
    client = app.test_client()
    response = client.get("/front/")
    assert response.status_code == 200
    assert response.data == b"front"
    assert "frontend" in app.blueprints


def test_nested_valid_blueprints_work():
    app = flask.Flask(__name__)
    parent = flask.Blueprint("parent", __name__, url_prefix="/parent")
    child = flask.Blueprint("child", __name__, url_prefix="/child")

    @child.route("/")
    def index():
        return "child"

    parent.register_blueprint(child)
    app.register_blueprint(parent)
    client = app.test_client()
    response = client.get("/parent/child/")
    assert response.status_code == 200
    assert response.data == b"child"


def test_rejected_empty_name_leaves_app_usable():
    app = flask.Flask(__name__)

    with pytest.raises(ValueError):
        flask.Blueprint("", __name__)

    assert app.blueprints == {}

    bp = flask.Blueprint("ok", __name__)

    @bp.route("/ok")
    def ok():
        return "ok"

    app.register_blueprint(bp)
    assert app.test_client().get("/ok").data == b"ok"
