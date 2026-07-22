"""Interactive Dash dashboard for voice intelligence analysis."""

from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path

import dash
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output, State, dcc, html

from app.audio_processing.features import FeatureExtractor
from app.audio_processing.processor import AudioProcessor
from app.config.settings import settings
from app.nlp.service import NLPService
from app.transcription.service import WhisperTranscriptionService
from app.utils.file_io import SUPPORTED_AUDIO_SUFFIXES, ensure_directories, save_upload

logger = logging.getLogger(__name__)


ensure_directories([settings.raw_audio_dir, settings.processed_audio_dir, settings.transcription_dir, settings.reports_dir])

audio_processor = AudioProcessor()
feature_extractor = FeatureExtractor()
transcription_service = WhisperTranscriptionService()
nlp_service = NLPService()


def create_dash_app() -> dash.Dash:
    app = dash.Dash(__name__, title="AI Voice Intelligence System", suppress_callback_exceptions=True)
    app.layout = html.Div(
        className="app-shell",
        children=[
            dcc.Store(id="analysis-store"),
            html.Header(
                className="topbar",
                children=[
                    html.Div(
                        children=[
                            html.H1("AI Voice Intelligence System"),
                            html.P("Upload speech audio, transcribe with Whisper, and inspect NLP signals."),
                        ]
                    ),
                    html.Div(className="status-pill", children="Whisper + NLP"),
                ],
            ),
            html.Main(
                className="grid",
                children=[
                    html.Section(
                        className="panel upload-panel",
                        children=[
                            html.H2("Audio Input"),
                            dcc.Upload(
                                id="audio-upload",
                                className="upload-box",
                                children=html.Div(["Drop an audio file here, or click to browse"]),
                                accept=",".join(sorted(SUPPORTED_AUDIO_SUFFIXES)),
                                multiple=False,
                            ),
                            html.Div(id="upload-status", className="upload-status"),
                            html.Div(
                                className="controls",
                                children=[
                                    dcc.Dropdown(
                                        id="language",
                                        options=[
                                            {"label": "English", "value": "en"},
                                            {"label": "Swedish", "value": "sv"},
                                            {"label": "Spanish", "value": "es"},
                                            {"label": "French", "value": "fr"},
                                            {"label": "German", "value": "de"},
                                        ],
                                        value=settings.default_language,
                                        clearable=False,
                                    ),
                                    html.Button("Analyze", id="analyze-button", n_clicks=0),
                                ],
                            ),
                            html.Div(id="run-status", className="run-status"),
                            html.Div(
                                className="download-row",
                                children=[
                                    html.Button("Download JSON", id="download-json-button"),
                                    html.Button("Download CSV", id="download-csv-button"),
                                    dcc.Download(id="download-json"),
                                    dcc.Download(id="download-csv"),
                                ],
                            ),
                        ],
                    ),
                    html.Section(className="panel", children=[html.H2("Waveform"), dcc.Graph(id="waveform-graph")]),
                    html.Section(
                        className="panel wide",
                        children=[
                            html.H2("Transcription"),
                            html.Div(
                                className="transcript-stack",
                                children=[
                                    html.H3("Original"),
                                    html.Pre(id="transcription-viewer"),
                                    html.Div(
                                        id="english-translation-block",
                                        children=[
                                            html.H3("English"),
                                            html.Pre(id="english-translation-viewer"),
                                        ],
                                    ),
                                ],
                            ),
                        ],
                    ),
                    html.Section(className="panel", children=[html.H2("Sentiment"), dcc.Graph(id="sentiment-chart")]),
                    html.Section(className="panel", children=[html.H2("Keywords"), html.Div(id="keyword-table")]),
                    html.Section(className="panel", children=[html.H2("Word Frequency"), dcc.Graph(id="word-frequency-chart")]),
                    html.Section(className="panel wide", children=[html.H2("Summary"), html.Div(id="summary-panel")]),
                ],
            ),
        ],
    )

    register_callbacks(app)
    app.index_string = INDEX_STRING
    return app


def register_callbacks(app: dash.Dash) -> None:
    @app.callback(
        Output("upload-status", "children"),
        Input("audio-upload", "filename"),
        prevent_initial_call=True,
    )
    def show_selected_file(filename: str | None) -> str:
        if not filename:
            return ""
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_AUDIO_SUFFIXES:
            supported = ", ".join(sorted(SUPPORTED_AUDIO_SUFFIXES))
            return f"Unsupported file: {filename}. Supported formats: {supported}."
        return f"Selected file: {filename}. Click Analyze to process it."

    @app.callback(
        Output("analysis-store", "data"),
        Output("run-status", "children"),
        Input("analyze-button", "n_clicks"),
        State("audio-upload", "contents"),
        State("audio-upload", "filename"),
        State("language", "value"),
        prevent_initial_call=True,
    )
    def run_pipeline(n_clicks: int, contents: str | None, filename: str | None, language: str) -> tuple[dict, str]:
        if not n_clicks or not contents or not filename:
            return {}, "Upload an audio file before running analysis."

        try:
            raw_path = save_upload(contents, filename, settings.raw_audio_dir)
            processed = audio_processor.preprocess(raw_path)
            features = feature_extractor.extract(processed.waveform, processed.sample_rate)
            transcription = transcription_service.transcribe(processed.processed_path, language=language)
            english_translation = ""
            if language != "en":
                try:
                    english_translation = transcription_service.translate_to_english(
                        processed.processed_path,
                        source_language=language,
                    ).text
                except Exception as exc:  # noqa: BLE001
                    logger.warning("English translation failed; continuing with original transcription: %s", exc)
            analysis = nlp_service.analyze(transcription.text, language=language)
            preview_step = max(1, len(processed.waveform) // 8000)

            payload = {
                "raw_path": str(raw_path),
                "processed_path": str(processed.processed_path),
                "duration_seconds": processed.duration_seconds,
                "sample_rate": processed.sample_rate,
                "waveform": processed.waveform[::preview_step].tolist(),
                "waveform_step": preview_step,
                "mfcc_shape": list(features.mfcc.shape),
                "mel_spectrogram_shape": list(features.mel_spectrogram.shape),
                "transcription": {
                    "text": transcription.text,
                    "language": transcription.language,
                    "segments": transcription.segments,
                    "json_path": str(transcription.json_path) if transcription.json_path else None,
                    "csv_path": str(transcription.csv_path) if transcription.csv_path else None,
                },
                "english_translation": english_translation,
                "nlp": asdict(analysis),
            }
            status = f"Processed {filename}: {processed.duration_seconds:.1f}s at {processed.sample_rate} Hz."
            return payload, status
        except Exception as exc:  # noqa: BLE001
            logger.exception("Pipeline failed")
            return {}, f"Analysis failed: {exc}"

    @app.callback(
        Output("waveform-graph", "figure"),
        Output("transcription-viewer", "children"),
        Output("english-translation-viewer", "children"),
        Output("english-translation-block", "style"),
        Output("sentiment-chart", "figure"),
        Output("keyword-table", "children"),
        Output("word-frequency-chart", "figure"),
        Output("summary-panel", "children"),
        Input("analysis-store", "data"),
    )
    def render_outputs(data: dict | None):
        if not data:
            return (
                empty_figure("Upload audio to view waveform"),
                "",
                "",
                {"display": "none"},
                empty_figure("No sentiment yet"),
                "",
                empty_figure("No words yet"),
                "",
            )

        waveform = data["waveform"]
        sample_rate = data["sample_rate"]
        waveform_step = data.get("waveform_step", 1)
        frame = pd.DataFrame(
            {
                "time": [(i * waveform_step) / sample_rate for i in range(len(waveform))],
                "amplitude": waveform,
            }
        )
        waveform_fig = px.line(frame, x="time", y="amplitude", title="Processed Waveform")
        waveform_fig.update_layout(margin=dict(l=20, r=20, t=45, b=20), template="plotly_white")

        transcription = data["transcription"]["text"]
        english_translation = data.get("english_translation") or ""
        translation_style = {"display": "block"} if english_translation else {"display": "none"}
        sentiment = data["nlp"]["sentiment"]
        sentiment_fig = go.Figure(
            go.Bar(
                x=[sentiment.get("label", "UNKNOWN")],
                y=[float(sentiment.get("score", 0.0))],
                marker_color=["#2f7d6d"],
            )
        )
        sentiment_fig.update_yaxes(range=[0, 1])
        sentiment_fig.update_layout(margin=dict(l=20, r=20, t=30, b=20), template="plotly_white")

        keywords = data["nlp"]["keywords"]
        keyword_table = dash_table(keywords, ["keyword", "score"])

        frequencies = pd.DataFrame(data["nlp"]["word_frequencies"])
        if frequencies.empty:
            freq_fig = empty_figure("No word frequencies")
        else:
            freq_fig = px.bar(frequencies, x="count", y="word", orientation="h", title="Top Terms")
            freq_fig.update_layout(margin=dict(l=20, r=20, t=45, b=20), template="plotly_white", yaxis={"categoryorder": "total ascending"})

        return (
            waveform_fig,
            transcription,
            english_translation,
            translation_style,
            sentiment_fig,
            keyword_table,
            freq_fig,
            data["nlp"]["summary"],
        )

    @app.callback(
        Output("download-json", "data"),
        Input("download-json-button", "n_clicks"),
        State("analysis-store", "data"),
        prevent_initial_call=True,
    )
    def download_json(n_clicks: int, data: dict | None):
        if not n_clicks or not data:
            return None
        path = data["transcription"].get("json_path")
        return dcc.send_file(path) if path else None

    @app.callback(
        Output("download-csv", "data"),
        Input("download-csv-button", "n_clicks"),
        State("analysis-store", "data"),
        prevent_initial_call=True,
    )
    def download_csv(n_clicks: int, data: dict | None):
        if not n_clicks or not data:
            return None
        path = data["transcription"].get("csv_path")
        return dcc.send_file(path) if path else None


def empty_figure(title: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(title=title, template="plotly_white", margin=dict(l=20, r=20, t=45, b=20))
    return fig


def dash_table(rows: list[dict], columns: list[str]) -> html.Table:
    return html.Table(
        className="data-table",
        children=[
            html.Thead(html.Tr([html.Th(col.replace("_", " ").title()) for col in columns])),
            html.Tbody([html.Tr([html.Td(row.get(col, "")) for col in columns]) for row in rows]),
        ],
    )


INDEX_STRING = """
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            body { margin: 0; font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #f6f7f9; color: #182026; }
            .app-shell { min-height: 100vh; }
            .topbar { display: flex; justify-content: space-between; align-items: center; gap: 24px; padding: 28px 36px 18px; border-bottom: 1px solid #dfe4ea; background: #ffffff; }
            h1 { margin: 0; font-size: 28px; letter-spacing: 0; }
            h2 { margin: 0 0 16px; font-size: 18px; letter-spacing: 0; }
            p { margin: 8px 0 0; color: #5d6875; }
            .status-pill { border: 1px solid #a7c4bb; color: #1f6458; padding: 8px 12px; border-radius: 999px; font-weight: 700; white-space: nowrap; }
            .grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px; padding: 24px 36px 40px; }
            .panel { background: #ffffff; border: 1px solid #dfe4ea; border-radius: 8px; padding: 20px; min-width: 0; }
            .wide { grid-column: 1 / -1; }
            .upload-box { border: 2px dashed #9aa8b6; border-radius: 8px; padding: 34px 20px; text-align: center; color: #405060; background: #fbfcfd; cursor: pointer; }
            .controls { display: grid; grid-template-columns: 1fr auto; gap: 12px; margin-top: 16px; align-items: center; }
            button { border: 1px solid #266b5f; background: #2f7d6d; color: white; border-radius: 6px; padding: 10px 14px; font-weight: 700; cursor: pointer; }
            .download-row { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 14px; }
            .upload-status { min-height: 22px; margin-top: 10px; color: #405060; font-weight: 600; overflow-wrap: anywhere; }
            .run-status { min-height: 24px; margin-top: 12px; color: #405060; }
            .transcript-stack h3 { margin: 14px 0 8px; font-size: 14px; color: #405060; letter-spacing: 0; }
            pre { white-space: pre-wrap; line-height: 1.55; margin: 0; }
            .data-table { width: 100%; border-collapse: collapse; font-size: 14px; }
            .data-table th, .data-table td { border-bottom: 1px solid #e8edf2; padding: 9px 6px; text-align: left; }
            @media (max-width: 900px) { .topbar { align-items: flex-start; flex-direction: column; padding: 22px; } .grid { grid-template-columns: 1fr; padding: 18px; } .controls { grid-template-columns: 1fr; } }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>{%config%}{%scripts%}{%renderer%}</footer>
    </body>
</html>
"""


dash_app = create_dash_app()
server = dash_app.server
