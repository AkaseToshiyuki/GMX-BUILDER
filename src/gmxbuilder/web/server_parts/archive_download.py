"""Pin a completed archive throughout its HTTP transfer, including Range requests."""

from __future__ import annotations

import os
from pathlib import Path

from starlette.responses import FileResponse


class ArchiveDownload(FileResponse):
    def __init__(self, path: Path):
        # A subsequent Check or Build may invalidate the old directory. Keep the
        # validated inode alive independently of its filesystem name.
        self._file = os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb")
        super().__init__(
            path,
            media_type="application/zip",
            filename="gmxbuilder-system.zip",
            stat_result=os.fstat(self._file.fileno()),
        )

    async def __call__(self, scope, receive, send):
        with self._file:
            self.path = f"/dev/fd/{self._file.fileno()}"
            # An ASGI server may open a pathsend target after this call returns.
            extensions = dict(scope.get("extensions", {}))
            extensions.pop("http.response.pathsend", None)
            await super().__call__({**scope, "extensions": extensions}, receive, send)
