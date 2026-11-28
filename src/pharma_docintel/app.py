from datetime import datetime

import gradio as gr

from .config import DEFAULT_MODEL, EXPORTS_DIR, OS_MODELS, TEMPERATURE, TOP_K
from .llm import available_models
from .store import EnhancedDocumentStore


doc_store = EnhancedDocumentStore()

# Collected while the app runs, so the timings can be averaged afterwards
query_metrics = []
query_retrieved_chunks = []


def to_paths(files):
    if not files:
        return []
    if not isinstance(files, list):
        files = [files]
    return [f if isinstance(f, str) else f.name for f in files]


def message_text(content):
    """Chatbot history content can be a plain string or a list of {"type": "text"} parts"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    if isinstance(content, dict):
        return content.get("text", "")
    return str(content)


def process_uploaded(files):
    if not files:
        return (
            "No files uploaded!",
            "Upload files",
            gr.update(visible=False),
            gr.update(visible=False),
            None
        )
    paths = to_paths(files)
    count = len(paths)
    # Only the part after last / shows the file name
    fnames = [p.split("/")[-1] for p in paths]
    status = f"✅ Successfully uploaded {count} file(s): {", ".join(fnames)}"
    info_status = "Process your Docs first to view the info"
    return status, info_status, gr.update(visible=True), gr.update(visible=True), paths


def process_files(files, model):
    if not files:
        yield "No files to process!", "Upload files", "", "", gr.update(choices=["All"], value="All")
        return

    yield "Processing... (classifying every page takes a while on a local model)", "Waiting...", "", "", gr.update(choices=["All"], value="All")

    success, stats = doc_store.process_pdf(to_paths(files), model=model)

    if success:
        info = """**Successfully Processed:**"""
        info_display = (
            f"- File: {stats["filename"]}\n"
            f"- Pages: {stats["total_pages"]}\n"
            f"- Documents Found: {stats["documents_found"]}\n"
            f"- Chunks Created: {stats["total_chunks"]}\n"
            f"- Types: {', '.join(stats["document_types"])}\n"
            f"- Time: {stats["processing_time"]}"
        )

        success_msg = f"🥳 Processed {len(files)} file(s). Ready for questions!"

        structure = doc_store.get_document_structure()

        structure_display = "\n".join(
            [
                f"- **{doc["type"]}** (Pages {doc["pages"]}, {doc["source"]}): {doc["chunks"]} chunks"
                for doc in structure
            ]
        )

        available_doc_types = ["All"] + stats["document_types"]

        yield success_msg, info, info_display, structure_display, gr.update(choices=available_doc_types, value="All")
    else:
        error_msg = f"Error: {stats.get("error", "Unknown error")}"
        yield error_msg, "Something's wrong", "", "", gr.update(choices=["All"], value="All")


def clear_files():
    info = "Waiting for PDF upload..."
    return (
        None, "", info, "", "", gr.update(choices=["All"], value="All"),
        gr.update(visible=False), gr.update(visible=False)
    )


def generate_answer(
        query, history, doc_filter=None, auto_route=True,
        num_chunks=TOP_K, model=DEFAULT_MODEL, temperature=TEMPERATURE
    ):
    history = history or []
    query = (query or "").strip()
    if not query:
        return "", history

    if not doc_store.is_ready:
        response = "Please upload and process a pharmaceutical PDF document first."
        return "", history + [
            {"role": "user", "content": query}, {"role": "assistant", "content": response}
        ]

    filter_type = None if doc_filter == "All" else doc_filter
    result, metrics, retrieved_chunks = doc_store.query(
        query,
        filter_type=filter_type,
        auto_route=auto_route and filter_type is None,
        k=int(num_chunks),
        model=model,
        temperature=temperature,
    )

    query_metrics.append(metrics)
    query_retrieved_chunks.append({"query": query, "chunks": retrieved_chunks})

    response = f"{result["answer"]}\n\n"

    if result['sources']:
        response += "**Sources:**\n"
        for src in result['sources']:
            response += f"- {src['doc_type']} (Pages {src['pages']}) - Relevance: {src['relevance']}\n"

    response += f"\n*Confidence: {result['confidence']:.1%} | Route: {result['filter_used']} | {metrics['Average Response Time']}*"

    return "", history + [{"role": "user", "content": query}, {"role": "assistant", "content": response}]


def export_chat(history):
    if not history:
        return gr.update(value=None, visible=False)

    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # create a default export file name
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = EXPORTS_DIR / f"chat_export_{stamp}.txt"

    # write an export file
    with open(fname, "w") as f:
        f.write("PDF Chat Assistant - Conversation Export")
        f.write(f"\nExported: {stamp}\n")
        f.write("=" * 60)
        f.write("\n")

        for item in history:
            label = "You" if item["role"] == "user" else "Assistant"
            f.write(f"{label}:  {message_text(item["content"])}\n\n")

    return gr.update(value=str(fname), visible=True)


def build_app():
    model_choices = available_models() or list(OS_MODELS)
    default_model = DEFAULT_MODEL if DEFAULT_MODEL in model_choices else model_choices[0]

    with gr.Blocks(title="Document Q&A Chatbot") as app:
        with gr.Column():
            gr.Markdown("# 📚 PDF Chat Assistant")
            gr.Markdown("Upload your pharmaceutical PDF bundle, choose a model, and ask away!")

        uploaded_state = gr.State(None)

        # only with row, the columns can be arranged side-by-side
        with gr.Row(equal_height=False):
            with gr.Column(scale=3):
                # =============================== Document Section ===============================
                gr.Markdown("### 📁 Documents")
                status_box = gr.Markdown("")

                upload_btn = gr.File(
                    label="Upload Pharmaceutical PDF",
                    file_types=[".pdf"],
                    file_count="multiple"
                )

                with gr.Row():
                    process_btn = gr.Button("Process Docs", visible=False, variant="primary")
                    clear_files_btn = gr.Button("Clear All", visible=False)

                # ============================ Model Settings Section ============================
                gr.Markdown("### ⚙️ Model Settings")
                model_dropdown = gr.Dropdown(
                    choices=model_choices,
                    value=default_model,
                    label="Model",
                    info="Classifies the pages and answers your questions."
                )

                temperature_slider = gr.Slider(
                    minimum=0.1,
                    maximum=1.0,
                    value=TEMPERATURE,
                    step=0.1,
                    label="Temperature",
                    info="Lower is stricter, higher is more creative."
                )

            with gr.Column(scale=2):
                # ================================== Document Info ==================================
                gr.Markdown("### ℹ️ Document Info")

                status_display = gr.Markdown(value="Waiting for PDF upload...")
                metadata_display = gr.Markdown(value="", label="Document Metadata")
                structure_display = gr.Markdown(value="", label="Document Structure")

                # ================================ Retrievals Section ================================
                gr.Markdown("### 🛠️  Retrieval Settings")

                doc_filter = gr.Dropdown(
                    choices=["All"],
                    value="All",
                    label="Document Type Filter",
                    info="Filter search to a specific pharmaceutical document type"
                )

                auto_route = gr.Checkbox(
                    value=True,
                    label="Auto-Route Queries",
                    info="Automatically detect the most relevant document type"
                )

                chunks_slider = gr.Slider(
                    minimum=1,
                    maximum=10,
                    value=TOP_K,
                    step=1,
                    label="Chunks to Retrieve",
                )

            with gr.Column(scale=5):
                # ================================= Chat Section =================================
                chatbot = gr.Chatbot(label="Chat", height=520)

                with gr.Row():
                    query_box = gr.Textbox(
                        placeholder="Ask a question about your docs...",
                        scale=9,
                        show_label=False,
                        container=False,
                    )

                    send_btn = gr.Button("➤", scale=1, min_width=48)

                with gr.Column():
                    gr.Markdown("*Quick Suggestions*")

                    with gr.Row():
                        example_btn1 = gr.Button("Summarize this document", size="sm")
                        example_btn2 = gr.Button("What are product specs?", size="sm")

                with gr.Row():
                    clear_btn = gr.Button("Clear Chat", size="sm")
                    export_btn = gr.Button("Export Chat", size="sm")

                with gr.Row():
                    export_file = gr.File(label="Download Export", visible=False, interactive=False)

        settings = [doc_filter, auto_route, chunks_slider, model_dropdown, temperature_slider]

        send_btn.click(generate_answer, inputs=[query_box, chatbot] + settings, outputs=[query_box, chatbot])
        query_box.submit(generate_answer, inputs=[query_box, chatbot] + settings, outputs=[query_box, chatbot])

        def ask_summary(history, *args):
            return generate_answer("Summarize the main points of this document", history, *args)

        def ask_product_specs(history, *args):
            return generate_answer("What are the product specifications for this product?", history, *args)

        example_btn1.click(ask_summary, inputs=[chatbot] + settings, outputs=[query_box, chatbot])
        example_btn2.click(ask_product_specs, inputs=[chatbot] + settings, outputs=[query_box, chatbot])

        upload_btn.upload(
            fn=process_uploaded,
            inputs=[upload_btn],
            outputs=[status_box, status_display, process_btn, clear_files_btn, uploaded_state],
        )

        process_btn.click(
            process_files,
            inputs=[uploaded_state, model_dropdown],
            outputs=[status_box, status_display, metadata_display, structure_display, doc_filter],
        )

        clear_files_btn.click(
            clear_files,
            outputs=[
                upload_btn, status_box, status_display, metadata_display,
                structure_display, doc_filter, process_btn, clear_files_btn,
            ],
        )

        export_btn.click(fn=export_chat, inputs=[chatbot], outputs=[export_file])

        clear_btn.click(lambda: ("", []), outputs=[query_box, chatbot])

    return app


def launch(share=False, port=None):
    if not available_models():
        print("No model downloaded yet. Run `docintel download` first (or `docintel download --models Phi` for the small one).")
    app = build_app()
    app.launch(theme=gr.themes.Ocean(), share=share, server_port=port)
