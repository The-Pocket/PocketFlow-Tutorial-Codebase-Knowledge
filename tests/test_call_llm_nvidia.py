import os
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("LOG_DIR", tempfile.mkdtemp(prefix="pocketflow-test-logs-"))

from utils import call_llm as call_llm_module  # noqa: E402

NVIDIA_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"


class TestCallLlmNvidia(unittest.TestCase):
    def setUp(self):
        self.env = {
            "LLM_PROVIDER": "NVIDIA",
            "NVIDIA_MODEL": NVIDIA_MODEL,
            "NVIDIA_BASE_URL": "https://integrate.api.nvidia.com",
            "NVIDIA_API_KEY": "test-key",
        }

    def _mock_response(self):
        response = mock.Mock()
        response.json.return_value = {
            "choices": [{"message": {"content": "hello from nvidia"}}]
        }
        response.raise_for_status.return_value = None
        return response

    def test_posts_to_nvidia_chat_completions(self):
        with mock.patch.dict(os.environ, self.env, clear=True), mock.patch.object(
            call_llm_module.requests, "post", return_value=self._mock_response()
        ) as post:
            result = call_llm_module.call_llm("Hi", use_cache=False)

        self.assertEqual(result, "hello from nvidia")
        post.assert_called_once()
        args, kwargs = post.call_args
        self.assertEqual(args[0], "https://integrate.api.nvidia.com/v1/chat/completions")
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer test-key")
        self.assertEqual(kwargs["json"]["model"], NVIDIA_MODEL)
        self.assertEqual(kwargs["json"]["messages"], [{"role": "user", "content": "Hi"}])

    def test_trailing_slash_base_url(self):
        self.env["NVIDIA_BASE_URL"] = "https://integrate.api.nvidia.com/"
        with mock.patch.dict(os.environ, self.env, clear=True), mock.patch.object(
            call_llm_module.requests, "post", return_value=self._mock_response()
        ) as post:
            call_llm_module.call_llm("Hi", use_cache=False)

        self.assertEqual(
            post.call_args[0][0], "https://integrate.api.nvidia.com/v1/chat/completions"
        )

    def test_missing_model_raises(self):
        del self.env["NVIDIA_MODEL"]
        with mock.patch.dict(os.environ, self.env, clear=True), mock.patch.object(
            call_llm_module.requests, "post"
        ) as post:
            with self.assertRaises(ValueError) as ctx:
                call_llm_module.call_llm("Hi", use_cache=False)
        self.assertIn("NVIDIA_MODEL", str(ctx.exception))
        post.assert_not_called()

    def test_missing_base_url_raises(self):
        del self.env["NVIDIA_BASE_URL"]
        with mock.patch.dict(os.environ, self.env, clear=True), mock.patch.object(
            call_llm_module.requests, "post"
        ) as post:
            with self.assertRaises(ValueError) as ctx:
                call_llm_module.call_llm("Hi", use_cache=False)
        self.assertIn("NVIDIA_BASE_URL", str(ctx.exception))
        post.assert_not_called()


if __name__ == "__main__":
    unittest.main()
