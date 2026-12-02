"""Original title and abstract fingerprint, independent of DDC."""

import hashlib

from raw_text import model_text
from records import norm


def content_key(title, abstract):
    """Identity of the original description, independent of physical location and DDC."""
    payload = norm(model_text(title)) + "\0" + norm(model_text(abstract))
    return hashlib.sha256(payload.encode("utf-8")).digest()
