import os

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    event,
    func,
    or_,
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "smiles3d.db")
engine = create_engine(f"sqlite:///{DB_PATH}", future=True, connect_args={"timeout": 30})


@event.listens_for(engine, "connect")
def _set_sqlite_pragma(dbapi_connection, connection_record):
    # WAL lets readers (Flask requests) proceed while a writer (seed.py, or
    # another request) holds the write lock, instead of the default
    # rollback-journal mode where a writer blocks all readers and vice versa.
    # busy_timeout makes any writer that does have to wait, retry for up to
    # 30s instead of raising "database is locked" immediately.
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA busy_timeout=30000")
    cursor.close()


SessionLocal = sessionmaker(bind=engine, future=True, expire_on_commit=False)

Base = declarative_base()


class Molecule(Base):
    __tablename__ = "molecules"

    id = Column(Integer, primary_key=True)
    smiles_canonical = Column(String(2000), unique=True, nullable=False, index=True)
    inchikey = Column(String(32), index=True, nullable=True)
    formula = Column(String(200), nullable=False)
    molecular_weight = Column(Float, nullable=False)
    names = Column(Text, nullable=True, default="")
    source = Column(String(20), nullable=False, default="user")
    num_atoms = Column(Integer, nullable=False)
    optimized_with = Column(String(100), nullable=False)
    molblock = Column(Text, nullable=False)
    pdb = Column(Text, nullable=False)
    xyz = Column(Text, nullable=False)
    warnings = Column(Text, nullable=True, default="")
    created_at = Column(DateTime, server_default=func.now())
    last_used_at = Column(DateTime, server_default=func.now(), onupdate=func.now())
    use_count = Column(Integer, nullable=False, default=1)

    conversions = relationship("ConversionLog", back_populates="molecule")

    def name_list(self):
        return [n for n in (self.names or "").split("|") if n]

    def add_name(self, name):
        if not name:
            return
        current = self.name_list()
        normalized = name.strip()
        if normalized and normalized.lower() not in (n.lower() for n in current):
            current.append(normalized)
            self.names = "|".join(current)

    def to_search_dict(self):
        return {
            "smiles": self.smiles_canonical,
            "names": self.name_list(),
            "formula": self.formula,
            "molecular_weight": self.molecular_weight,
            "num_atoms": self.num_atoms,
            "source": self.source,
            "use_count": self.use_count,
        }


class ConversionLog(Base):
    __tablename__ = "conversion_log"

    id = Column(Integer, primary_key=True)
    raw_input = Column(String(500), nullable=False)
    input_type = Column(String(20), nullable=True)
    resolved_smiles = Column(String(2000), nullable=True)
    molecule_id = Column(Integer, ForeignKey("molecules.id"), nullable=True)
    success = Column(Boolean, nullable=False)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime, server_default=func.now())

    molecule = relationship("Molecule", back_populates="conversions")


def init_db():
    Base.metadata.create_all(engine)


def get_session():
    return SessionLocal()


def find_molecule_by_text(session, text):
    """Case-insensitive lookup by known name or formula in the local seeded library."""
    text_lower = text.strip().lower()
    if not text_lower:
        return None
    candidates = session.query(Molecule).filter(
        or_(
            func.lower(Molecule.names).like(f"%{text_lower}%"),
            func.lower(Molecule.formula) == text_lower,
        )
    ).all()
    for mol in candidates:
        if text_lower == mol.formula.lower():
            return mol
        if text_lower in (n.lower() for n in mol.name_list()):
            return mol
    return None


def find_molecule_by_smiles(session, smiles_canonical):
    return (
        session.query(Molecule)
        .filter(Molecule.smiles_canonical == smiles_canonical)
        .one_or_none()
    )


def search_molecules(session, query, limit=25):
    query = (query or "").strip().lower()
    q = session.query(Molecule)
    if query:
        like = f"%{query}%"
        q = q.filter(
            or_(
                func.lower(Molecule.names).like(like),
                func.lower(Molecule.formula).like(like),
                func.lower(Molecule.smiles_canonical).like(like),
            )
        )
    return q.order_by(Molecule.last_used_at.desc()).limit(limit).all()


def recent_conversions(session, limit=20):
    return (
        session.query(ConversionLog)
        .order_by(ConversionLog.created_at.desc())
        .limit(limit)
        .all()
    )
