"""Offline browser integration check: python tests/browser_smoke.py.

Routes both provider URLs to a local fixture. Never logs in or sends real chat requests.
Requires installed Chrome and requirements-sessions.txt.
"""
import io
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image
from playwright.sync_api import sync_playwright
from browser_session import BrowserSession


FIXTURE = """<!doctype html><html><body>
<div id="prompt-textarea" class="ProseMirror" contenteditable="true" role="textbox"></div>
<input type="file" onchange="document.querySelector('#attachment').hidden=false">
<button id="attachment" aria-label="Remove attachment" hidden>reference.jpg</button>
<button data-testid="send-button" aria-label="Send message" onclick="reply()">Send</button>
<script>
window.sends=0;
function reply() {
  window.sends++;
  let prompt=document.querySelector('#prompt-textarea').innerText;
  let token=prompt.match(/\\"request_id\\": \\"([^\\"]+)/)[1];
  let result=document.createElement('div');
  result.setAttribute('data-message-author-role','assistant');
  result.className='font-claude-response';
  result.innerText=JSON.stringify({request_id:token,data:{ok:true}});
  document.body.appendChild(result);
}
</script></body></html>"""


def main():
    with tempfile.TemporaryDirectory() as temp, sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        try:
            for provider in ("chatgpt", "claude"):
                context = browser.new_context()
                context.route("**/*", lambda route: route.fulfill(body=FIXTURE, content_type="text/html"))
                session = BrowserSession(provider, Path(temp) / (provider + ".json"), Path(temp) / "profile", timeout=15)
                session.page = context.new_page()
                buffer = io.BytesIO()
                Image.new("RGB", (20, 20), "red").save(buffer, format="JPEG")
                schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
                data = session.request("Catalogue", {}, schema, image_bytes=buffer.getvalue())
                assert data == {"ok": True}
                assert session.page.evaluate("window.sends") == 1
                assert session.request("Catalogue", {}, schema, image_bytes=buffer.getvalue()) == data
                assert session.page.evaluate("window.sends") == 1, "Recovery resubmitted the request"
                session.acknowledge()
                assert json.loads(session.state_path.read_text()) is None
                context.close()
                print(provider + ": upload, submit, response validation and recovery passed (offline fixture)")
        finally:
            browser.close()


if __name__ == "__main__":
    main()
