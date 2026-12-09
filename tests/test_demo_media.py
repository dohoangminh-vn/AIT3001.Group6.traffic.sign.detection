"""Exercise the HTTP media middleware; AppTest does not make media requests."""

import asyncio
import gzip
import importlib.util
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "Streamlit is optional")
class DemoMediaTests(unittest.TestCase):
    def test_encoded_preview_passes_through_streamlit_without_reencoding(self):
        import numpy as np
        from streamlit.elements.lib import image_utils
        from streamlit.elements.lib.layout_utils import LayoutConfig
        from src.video_demo import encode_preview

        preview = np.full((540, 960, 3), [140, 70, 20], dtype=np.uint8)
        encoded = encode_preview(preview)
        # Match the previous Streamlit numpy->JPEG path, including quality.
        self.assertEqual(encoded, image_utils._np_array_to_bytes(preview, "JPEG"))
        with patch.object(image_utils, "_pil_to_bytes", wraps=image_utils._pil_to_bytes) as encode:
            for _ in range(5):
                image_utils.image_to_url(encoded, LayoutConfig(width="stretch"), False, "RGB", "JPEG", "preview")
            encode.assert_not_called()

    def test_media_responses_send_headers_before_body(self):
        from starlette.responses import Response
        from streamlit.web.server.starlette.starlette_gzip_middleware import MediaAwareGZipMiddleware

        async def request(media_type, accept_encoding):
            messages = []

            async def send(message):
                if not messages and message["type"] != "http.response.start":
                    raise AssertionError("Media body was sent before HTTP response headers")
                messages.append(message)

            async def receive():
                return {"type": "http.request", "body": b"", "more_body": False}

            scope = {"type": "http", "method": "GET", "path": "/media/result.mp4",
                     "headers": [(b"accept-encoding", accept_encoding)]}
            payload = b"video-or-preview-bytes" * 50
            app = MediaAwareGZipMiddleware(Response(payload, media_type=media_type))
            await app(scope, receive, send)
            self.assertEqual(messages[0]["type"], "http.response.start")
            self.assertEqual(messages[0]["status"], 200)
            headers = dict(messages[0]["headers"])
            body = b"".join(item.get("body", b"") for item in messages[1:])
            if media_type.startswith("video/"):
                self.assertNotIn(b"content-encoding", headers)
            if headers.get(b"content-encoding") == b"gzip":
                body = gzip.decompress(body)
            self.assertEqual(body, payload)

        for media_type in ("video/mp4", "image/jpeg"):
            for accept_encoding in (b"gzip", b"identity"):
                with self.subTest(media_type=media_type, accept_encoding=accept_encoding):
                    asyncio.run(request(media_type, accept_encoding))


if __name__ == "__main__":
    unittest.main()
