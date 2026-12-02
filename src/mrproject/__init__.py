from mrproject.main import main_nav, test

import asyncio

def run() -> None:
    # test()
    asyncio.run(main_nav())

if __name__ == "__main__":
    run()