"""Focused electro-optic modulator database checks; no numerical engine or campaign execution."""
if __package__:
    from .build_db import _shared, db
else:
    from build_db import _shared, db

fixture = db.fixture
cell = _shared.cell
main = db.verify


if __name__ == "__main__":
    raise SystemExit(main())
