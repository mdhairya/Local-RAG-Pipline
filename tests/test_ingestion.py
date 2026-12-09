import pytest

from exceptions import DocumentIngestionError
from ingestion import load_and_chunk_documents


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [(0, 0), (-1, 0), (100, -1), (100, 100), (100, 150)],
)
def test_ingestion_rejects_invalid_chunk_configuration(chunk_size, chunk_overlap):
    with pytest.raises(DocumentIngestionError):
        load_and_chunk_documents(
            data_dir="unused",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
