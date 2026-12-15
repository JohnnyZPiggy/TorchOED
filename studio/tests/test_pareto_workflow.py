import json
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from torchoed_studio.server import Handler, handle

CHEMREACT = [dict(name="Time", low=80, high=90), dict(name="Temp", low=170, high=180)]
OATS = [dict(name="Variety", levels=["Victory", "Golden Rain", "Marvellous"]),
        dict(name="nitro", levels=[0, 0.2, 0.4, 0.6])]


def test_pareto_chemreact_values_and_monotonicity():
    req = dict(factors=CHEMREACT, model="quadratic", levels=3, points=11)
    out = handle("/api/pareto", req)
    assert abs(out["log_d"][0] - (-0.82558875)) < 1e-6
    assert abs(out["log_a"][0] - (-2.88436329)) < 1e-6
    assert abs(out["log_d"][-1] - (-0.74529607)) < 1e-6
    assert abs(out["log_a"][-1] - (-3.05234653)) < 1e-6
    assert abs(out["delta"] - 1.54602e-3) < 1e-6
    assert out["max_gap"] <= 1e-8
    assert all(out["log_d"][i] <= out["log_d"][i + 1] + 1e-12 for i in range(10))
    assert all(out["log_a"][i] >= out["log_a"][i + 1] - 1e-12 for i in range(10))
    assert all(abs(sum(w) - 1.0) < 1e-12 for w in out["weights"])


def test_pareto_categorical_error_and_http_roundtrip():
    with pytest.raises(ValueError, match="pareto needs numeric factors"):
        handle("/api/pareto", dict(factors=OATS, model="linear", levels=3, points=11))
    req_body = dict(factors=CHEMREACT, model="quadratic", levels=3, points=11)
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/api/pareto"
            req = Request(url, data=json.dumps(req_body).encode(), headers={"Content-Type": "application/json"})
            with urlopen(req) as resp:
                assert json.load(resp) == handle("/api/pareto", req_body)
            bad = Request(url, data=json.dumps(dict(factors=OATS, model="linear")).encode(),
                          headers={"Content-Type": "application/json"})
            with pytest.raises(HTTPError) as exc:
                urlopen(bad)
            assert exc.value.code == 400
        finally:
            server.shutdown()
            thread.join()
