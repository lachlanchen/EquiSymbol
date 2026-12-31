"""Exercise intentional cancellation with both response consumers attached.

The original probe clones the application's response to inspect it in the
browser. It does not consume that second stream on Clear. Observe the clone
before that event so its expected AbortError cannot cause an unhandled
rejection. Original application exceptions and all response checks remain live.
"""

import sys
from pathlib import Path
from . import browser as driver


class ObserveClear(driver.Probe):
    def click(self, k):
        active = k == "clear" and self.box("submit").evaluate(
            "node=>node.classList.contains('abort')"
        )
        if active:
            self.tab.evaluate("""()=>{
              const p=window.__deskRead;
              if(!(p instanceof Promise)) throw Error("Missing clone");
              window.__cancelledRead=p.then(
                ()=>"completed", error=>{
                  if(error.name!=="AbortError")throw error;
                  return error.name;
                });
            }""")
        super().click(k)
        if active:
            status = self.tab.evaluate("()=>window.__cancelledRead")
            assert status in ("completed", "AbortError")
            print("Intentional Clear, observer stream", status, flush=True)
            self.check()


def main():
    driver.FILES = [*driver.FILES, Path(__file__).relative_to(Path.cwd())]
    driver.Probe = ObserveClear
    driver.main(*sys.argv[1:])


if __name__ == "__main__":
    main()
