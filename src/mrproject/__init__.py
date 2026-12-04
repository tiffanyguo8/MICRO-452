from mrproject.main import main_nav, test
from mrproject.main_bis import main_nav_bis
from mrproject.main_ter import main_nav_ter

import asyncio

def run() -> None:
    # test()
    # asyncio.run(main_nav())
    asyncio.run(main_nav_bis())
    # asyncio.run(main_nav_ter())

if __name__ == "__main__":
    run()