import io

from modules import data_engine


def test_read_csv_source_extracts_embedded_csv_from_webarchive_like_bytes():
    wrapped = (
        b"bplist00junk<html><body><pre>"
        b"timestamp,video_id,region,views\n"
        b"2024-01-01 00:00:00,VID_1,US,100\n"
        b"2024-01-02 00:00:00,VID_2,IN,250\n"
        b"</pre></body></html>"
    )

    df = data_engine.read_csv_source(io.BytesIO(wrapped))

    assert list(df.columns) == ["timestamp", "video_id", "region", "views"]
    assert len(df) == 2
    assert df.iloc[1]["views"] == 250


def test_prepare_dataframe_does_not_treat_sentiment_as_time_column():
    wrapped = (
        b"bplist00junk<html><body><pre>"
        b"timestamp,sentiment_score,views\n"
        b"2024-01-01 00:00:00,-0.25,100\n"
        b"2024-01-02 00:00:00,0.50,250\n"
        b"</pre></body></html>"
    )

    df = data_engine.prepare_dataframe(data_engine.read_csv_source(io.BytesIO(wrapped)))

    assert str(df["timestamp"].dtype).startswith("datetime64")
    assert str(df["sentiment_score"].dtype) == "float64"
