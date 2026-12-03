import sqlite3
from datetime import datetime, timezone

# Connect to our AI Knowledge Warehouse database
conn = sqlite3.connect("knowledge_base.db")
cursor = conn.cursor()

# Create table storing cleaned document chunks + metadata for RAG retrieval
cursor.execute("""
CREATE TABLE IF NOT EXISTS document_chunks (
    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
    company TEXT NOT NULL DEFAULT 'default',
    doc_title TEXT NOT NULL,
    department TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    chunk_text TEXT NOT NULL,
    word_count INTEGER NOT NULL,
    ingested_at TEXT NOT NULL
)
""")

# Clear old chunks so re-running stays idempotent (zero duplicate chunks)
cursor.execute("DELETE FROM document_chunks")

# Realistic raw SaaS company knowledge documents (Policies, Billing, Security, Onboarding)
raw_documents = [
    {
        "company": "default",
        "title": "Enterprise Refund & Cancellation Policy",
        "department": "Billing",
        "content": (
            "Enterprise customers on annual contracts may cancel at any time with 30 days written notice before renewal. "
            "Full refunds are issued within 14 business days if requested within the first 30 days of initial activation. "
            "If an Enterprise invoice fails due to an expired card, the account enters a 14-day past_due grace period before suspension."
        )
    },
    {
        "title": "SOC2 Data Security & Encryption Standards",
        "department": "Security",
        "content": (
            "All customer production databases are encrypted at rest using AES-256 and in transit via TLS 1.3. "
            "API keys and database credentials must never be hardcoded in source repositories and must be stored in environment secrets. "
            "Automated daily backups are retained for 30 days across isolated cloud regions."
        )
    },
    {
        "title": "API Rate Limits & Webhook Retry Guide",
        "department": "Engineering",
        "content": (
            "Standard Pro tier workspaces are limited to 1,000 API requests per minute, while Enterprise workspaces receive 10,000 requests per minute. "
            "When an external webhook fails with HTTP 429 or 503, the ingestion pipeline automatically retries with exponential backoff up to 3 times. "
            "All failed payloads are logged to the dead-letter audit table for engineering inspection."
        )
    },
    {
        "company": "nuel",
        "title": "Nuel Overview & High-Stakes Industries",
        "department": "Company Overview",
        "content": (
            "Nuel helps leaders in Agriculture, Oil and Gas, Mining, and Manufacturing cut costs, avoid disruptions, and make confident supply chain decisions. "
            "Nuel turns complex operational data into timely actionable decisions so companies act faster, reduce risk, and operate lean instead of relying on static spreadsheets."
        ),
    },
    {
        "company": "nuel",
        "title": "Nuel Real-Time External Risk Signals",
        "department": "Data & Signals",
        "content": (
            "Nuel continuously tracks real-time external signals including Economic Data Wage Spike Alerts, Supply Chain Raw Material Shortages, and Weather Drought Risk Alerts. "
            "Nuel evaluates real-time operational impact and translates external market and climate signals directly into supply chain decisions."
        ),
    },
    {
        "company": "nuel",
        "title": "Nuel Supply Chain Solutions & ERP Deployment",
        "department": "Product & Architecture",
        "content": (
            "Nuel provides six targeted solutions: Inventory Optimization, Shipping Optimization, Downtime Reduction, Demand Forecasting, Production Analysis, and Last-Minute Order Reduction. "
            "Nuel deploys quickly alongside your existing ERP and planning systems without requiring you to replace your current ERP infrastructure."
        ),
    },
    {
        "company": "agentpress",
        "title": "AgentPress Core Product & Architecture",
        "department": "Product & Architecture",
        "content": (
            "AgentPress builds AI agents that interview mid-market teams to discover automation opportunities, rank ROI workflows, and deliver working prototypes. "
            "AgentPress connects securely with SaaS and homegrown back-office systems under SOC 2 Type II compliance on AWS or on-prem."
        ),
    },
    {
        "company": "agentpress",
        "title": "AgentPress Competitive Landscape & Moat",
        "department": "Competitive Intelligence",
        "content": (
            "Unlike generic horizontal chatbot builders or legacy RPA tools like UiPath, AgentPress automates employee discovery interviews and ships custom prebuilt back-office workflows. "
            "AgentPress delivered $2.1M in annual labor savings for clients like A Place for Mom."
        ),
    },
    {
        "company": "agentpress",
        "title": "AgentPress Market Growth & Profitability Drivers",
        "department": "Market & Financial Strategy",
        "content": (
            "Mid-market B2B workflow automation is growing rapidly as CFOs prioritize measurable labor savings and faster invoice collection over experimental AI pilots. "
            "Prebuilt back-office workflow modules drive high-margin recurring deployment and expansion revenue."
        ),
    },
    {
        "company": "irukadark",
        "title": "IrukaDark Core Product & Capabilities",
        "department": "Product & Architecture",
        "content": (
            "IrukaDark by CORe is a lightweight desktop Super sub-AI built to automate everyday PC friction. "
            "IrukaDark handles browser tab organization, article summarization, email management, and LLM-assisted micro-tasks."
        ),
    },
    {
        "company": "irukadark",
        "title": "IrukaDark Competitive Landscape & Moat",
        "department": "Competitive Intelligence",
        "content": (
            "While heavy enterprise suites like Microsoft Copilot target large corporate contracts, IrukaDark focuses on blazing-fast desktop execution and zero-friction PC automation. "
            "IrukaDark wins prosumers and daily PC users who need instant micro-task speed."
        ),
    },
    {
        "company": "irukadark",
        "title": "IrukaDark Market Growth & Profitability Drivers",
        "department": "Market & Financial Strategy",
        "content": (
            "Desktop AI assistants represent a fast-expanding productivity market where low-latency API routing keeps inference costs low. "
            "Lightweight local execution supports high-margin subscription growth."
        ),
    },

]

ingested_time = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
total_chunks = 0

# Split each document into sentence-level chunks with rich metadata
for doc in raw_documents:
    sentences = [s.strip() + "." for s in doc["content"].split(".") if s.strip()]
    for idx, sentence in enumerate(sentences, start=1):
        words = len(sentence.split())
        cursor.execute("""
            INSERT INTO document_chunks (company, doc_title, department, chunk_index, chunk_text, word_count, ingested_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (doc.get("company", "default"), doc["title"], doc["department"], idx, sentence, words, ingested_time))
        total_chunks += 1

conn.commit()
conn.close()

print(f"SUCCESS: Ingested {len(raw_documents)} documents into {total_chunks} searchable RAG chunks in knowledge_base.db!")
