"""允许通过 python3 -m apiary_route_rnk 直接调用命令行入口。"""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
