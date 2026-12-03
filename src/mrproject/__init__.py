from mrproject.main import main_nav, test
from mrproject.main_bis import main_nav_bis

import asyncio

def run() -> None:
    # test()
    asyncio.run(main_nav_bis())
    # asyncio.run(main_nav())

if __name__ == "__main__":
    run()