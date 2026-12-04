"""Check every Streamlit page in-process without launching an external browser."""
from streamlit.testing.v1 import AppTest
from src.project import ROOT,write_json


def main():
    at=AppTest.from_file(str(ROOT/"app.py"),default_timeout=30).run()
    pages={"Home":"ready"}
    assert not at.exception
    for page in ("prediction","explanations","dataset","performance","research"):
        at.switch_page(f"app_pages/{page}.py").run()
        if at.exception:
            raise RuntimeError(at.exception[0].message)
        pages[page]="ready"
    write_json(ROOT/"reports/phase15_pages.json",pages)
    print(pages)


if __name__=="__main__":
    main()
