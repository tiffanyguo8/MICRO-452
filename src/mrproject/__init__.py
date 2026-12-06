# from useless_classes.main import test
from classes.main import main_nav_bis, test
# from main_ter import main_nav_ter

import asyncio

def run() -> None:
    # test()
    # asyncio.run(main_nav())
    asyncio.run(main_nav_bis())
    # asyncio.run(main_nav_ter())

if __name__ == "__main__":
    run()