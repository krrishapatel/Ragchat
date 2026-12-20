DEMO_STORE ?= ./data/demo-chroma
DEMO_QUESTION ?= When is the best time of day to water?

.PHONY: demo sample-pdf

# Ingest the sample handbook into its own store and ask it one question.
# Needs Ollama running with llama3.2 and nomic-embed-text pulled.
demo:
	RAGCHAT_CHROMA_PERSIST_DIR=$(DEMO_STORE) ragchat ingest examples/garden-handbook.pdf
	RAGCHAT_CHROMA_PERSIST_DIR=$(DEMO_STORE) ragchat query "$(DEMO_QUESTION)"

# Rebuild examples/garden-handbook.pdf. Needs the examples extra.
sample-pdf:
	python examples/make_sample_pdf.py
