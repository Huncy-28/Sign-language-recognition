from project27.data.manifest_schema import MANIFEST_COLUMNS


def test_manifest_schema_has_sample_and_signer_fields():
    assert "sample_id" in MANIFEST_COLUMNS
    assert "signer_id" in MANIFEST_COLUMNS
    assert "relative_video_path" in MANIFEST_COLUMNS
    assert "sequence_type" in MANIFEST_COLUMNS
