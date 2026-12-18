import json
import time
import urllib.error
import urllib.request


class MediaError(RuntimeError):
    pass


class ImageClient:
    def __init__(self, base_url, api_key, model, timeout=120):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def generate(self, prompt, size="1024x1024"):
        payload = self._post(
            "/images/generations",
            {"model": self.model, "prompt": prompt, "n": 1, "size": size},
        )
        try:
            item = payload["data"][0]
        except (KeyError, IndexError) as exc:
            raise MediaError(f"unexpected image response shape: {payload}") from exc
        return item.get("url") or item.get("b64_json")

    def _post(self, path, body):
        request = urllib.request.Request(
            self.base_url + path,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": "ai-agent/0.1",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise MediaError(f"image request failed with HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise MediaError(f"image request failed: {exc.reason}") from exc


class VideoClient:
    def __init__(self, base_url, api_key, model, poll_interval=5.0, max_wait=600.0, timeout=120):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.poll_interval = poll_interval
        self.max_wait = max_wait
        self.timeout = timeout

    def generate(self, prompt, duration_seconds=5):
        job = self._request("POST", "/videos/generations", {
            "model": self.model,
            "prompt": prompt,
            "duration_seconds": duration_seconds,
        })
        job_id = job.get("id")
        if not job_id:
            return job.get("url")
        deadline = time.monotonic() + self.max_wait
        while time.monotonic() < deadline:
            status = self._request("GET", f"/videos/generations/{job_id}")
            state = status.get("status")
            if state == "completed":
                return status.get("url")
            if state in ("failed", "error"):
                raise MediaError(f"video job {job_id} failed: {status}")
            time.sleep(self.poll_interval)
        raise MediaError(f"video job {job_id} timed out after {self.max_wait}s")

    def _request(self, method, path, body=None):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        request = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": "ai-agent/0.1",
            },
            method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise MediaError(f"video request failed with HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise MediaError(f"video request failed: {exc.reason}") from exc
