import os
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable, PageBreak
)
from reportlab.pdfgen import canvas


class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8.5)
        self.setFillColor(colors.HexColor("#64748B"))
        if self._pageNumber > 1:
            self.drawString(54, 752, "microgpt — Complete A-to-Z Technical & Interview Guide")
            self.setStrokeColor(colors.HexColor("#E2E8F0"))
            self.setLineWidth(0.5)
            self.line(54, 744, 558, 744)
        self.drawRightString(558, 36, f"Page {self._pageNumber} of {page_count}")
        self.drawString(54, 36, "microgpt | Complete A-to-Z Reference")
        self.setStrokeColor(colors.HexColor("#E2E8F0"))
        self.setLineWidth(0.5)
        self.line(54, 48, 558, 48)
        self.restoreState()


def build_pdf(filename="microgpt_complete_guide.pdf"):
    doc = SimpleDocTemplate(
        filename,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54,
    )
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "Title", parent=styles["Normal"], fontName="Helvetica-Bold",
        fontSize=22, leading=26, textColor=colors.HexColor("#0F172A"), spaceAfter=6
    )
    subtitle_style = ParagraphStyle(
        "Subtitle", parent=styles["Normal"], fontName="Helvetica",
        fontSize=11, leading=15, textColor=colors.HexColor("#475569"), spaceAfter=12
    )
    h1_style = ParagraphStyle(
        "H1", parent=styles["Normal"], fontName="Helvetica-Bold",
        fontSize=14, leading=18, textColor=colors.HexColor("#1E3A8A"),
        spaceBefore=14, spaceAfter=6, keepWithNext=True
    )
    h2_style = ParagraphStyle(
        "H2", parent=styles["Normal"], fontName="Helvetica-Bold",
        fontSize=11, leading=14, textColor=colors.HexColor("#0F172A"),
        spaceBefore=9, spaceAfter=3, keepWithNext=True
    )
    body_style = ParagraphStyle(
        "Body", parent=styles["Normal"], fontName="Helvetica",
        fontSize=9.5, leading=13.5, textColor=colors.HexColor("#334155"), spaceAfter=5
    )
    bullet_style = ParagraphStyle(
        "Bullet", parent=styles["Normal"], fontName="Helvetica",
        fontSize=9.5, leading=13.5, textColor=colors.HexColor("#334155"),
        leftIndent=14, spaceAfter=3
    )
    code_style = ParagraphStyle(
        "Code", parent=styles["Normal"], fontName="Courier",
        fontSize=8.5, leading=11.5, textColor=colors.HexColor("#0F172A"),
        backColor=colors.HexColor("#F1F5F9"), leftIndent=10, rightIndent=10,
        spaceBefore=3, spaceAfter=6
    )
    q_style = ParagraphStyle(
        "Q", parent=styles["Normal"], fontName="Helvetica-Bold",
        fontSize=10, leading=13.5, textColor=colors.HexColor("#1E3A8A"),
        spaceBefore=7, spaceAfter=2, keepWithNext=True
    )
    th_style = ParagraphStyle(
        "TH", parent=styles["Normal"], fontName="Helvetica-Bold",
        fontSize=9, leading=11, textColor=colors.white
    )
    td_style = ParagraphStyle(
        "TD", parent=styles["Normal"], fontName="Helvetica",
        fontSize=8.5, leading=11, textColor=colors.HexColor("#1E293B")
    )

    story = []

    # Cover / Header
    story.append(Paragraph("microgpt: Complete A-to-Z Technical Guide", title_style))
    story.append(Paragraph(
        "Step-by-step deep dive into every file, tensor shape, mathematical equation, training mechanic, "
        "and interview question for your character-level GPT.", subtitle_style
    ))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#2563EB"), spaceAfter=10))

    # 1. Project Map
    story.append(Paragraph("1. Project Architecture & File Map (A to Z)", h1_style))
    story.append(Paragraph(
        "microgpt is a minimal, self-contained Decoder-Only Transformer (GPT) written from scratch in PyTorch. "
        "Every file has a single, clear responsibility:", body_style
    ))
    file_rows = [
        [Paragraph("File", th_style), Paragraph("Role", th_style), Paragraph("Key Symbols / Outputs", th_style)],
        [Paragraph("model.py", td_style), Paragraph("Core Transformer architecture", td_style), Paragraph("Config, Attention, MLP, Block, GPT, generate()", td_style)],
        [Paragraph("train.py", td_style), Paragraph("Data loading, batching, training loop", td_style), Paragraph("get_batch(), get_lr(), estimate_loss(), microgpt.pt", td_style)],
        [Paragraph("sample.py", td_style), Paragraph("Load checkpoint & generate text", td_style), Paragraph("torch.load(), temperature, top_k sampling", td_style)],
        [Paragraph("test_model.py", td_style), Paragraph("Automated correctness tests", td_style), Paragraph("test_cannot_see_the_future, test_starting_loss", td_style)],
        [Paragraph("demo.ipynb", td_style), Paragraph("Interactive interview walkthrough", td_style), Paragraph("Dataset switcher (input.txt / names.txt) + plots", td_style)],
    ]
    t_files = Table(file_rows, colWidths=[90, 180, 234])
    t_files.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
    ]))
    story.append(t_files)

    # 2. Step 1: Data & Tokenization
    story.append(Paragraph("2. Step 1 — Data Pipeline & Character Tokenization (train.py)", h1_style))
    story.append(Paragraph("<b>A. Vocabulary & Mapping:</b>", h2_style))
    story.append(Paragraph(
        "• Read raw text as a string. Extract all unique characters sorted: <b>chars = sorted(set(text))</b>.<br/>"
        "• Build lookup dictionaries: <b>stoi</b> (character -> int) and <b>itos</b> (int -> character).<br/>"
        "• For Tiny Shakespeare (input.txt): 1,115,394 chars, vocab_size = 65.<br/>"
        "• For Names (names.txt): 228,145 chars (32,032 names), vocab_size = 27 (a-z + newline).", bullet_style
    ))
    story.append(Paragraph("<b>B. Train / Validation Split:</b>", h2_style))
    story.append(Paragraph(
        "• First 90% of tokens -> <b>train_data</b>; last 10% -> <b>val_data</b>. "
        "Validation data is never used for gradient updates, only to measure generalization.", bullet_style
    ))
    story.append(Paragraph("<b>C. Sliding-Window Batching (get_batch):</b>", h2_style))
    story.append(Paragraph(
        "• Randomly sample <b>B</b> starting indices <i>i</i>. Extract <b>x = d[i : i+T]</b> and <b>y = d[i+1 : i+T+1]</b>.<br/>"
        "• Shape of both <b>x</b> and <b>y</b> is <b>(B, T)</b> = (32, 128). At every position <i>t</i>, the model sees "
        "tokens 0..t and must predict y[t] = x[t+1].", bullet_style
    ))

    # 3. Step 2: Model Architecture
    story.append(Paragraph("3. Step 2 — Model Architecture Line-by-Line (model.py)", h1_style))
    story.append(Paragraph("<b>A. Embeddings & Weight Tying:</b>", h2_style))
    story.append(Paragraph(
        "• <b>tok_emb</b>: Embedding(vocab_size, n_embd) maps each token ID to a 256-dim vector.<br/>"
        "• <b>pos_emb</b>: Embedding(block_size, n_embd) encodes position 0..T-1 (since attention is permutation-invariant).<br/>"
        "• <b>x = drop(tok_emb(idx) + pos_emb(pos))</b> -> shape <b>(B, T, C)</b>.<br/>"
        "• <b>Weight Tying</b>: <b>self.head.weight = self.tok_emb.weight</b>. Input and output share the same matrix, "
        "saving |V| x C parameters and enforcing semantic symmetry.", bullet_style
    ))

    story.append(Paragraph("<b>B. Causal Multi-Head Self-Attention (Attention):</b>", h2_style))
    story.append(Paragraph(
        "1. <b>Fused QKV Projection</b>: Linear(C, 3*C) produces Q, K, V in one matrix multiply, split into 3 tensors of (B, T, C).<br/>"
        "2. <b>Head Splitting</b>: Reshape to (B, nh, T, hs) where nh=4 heads and hs = C // nh = 64.<br/>"
        "3. <b>Scaled Dot-Product</b>: att = (Q @ K^T) / sqrt(hs) -> shape (B, nh, T, T). Scaling by 1/sqrt(64) = 1/8 prevents "
        "large dot products from saturating softmax into tiny gradients.<br/>"
        "4. <b>Causal Masking</b>: Lower-triangular mask (torch.tril) sets future positions (j > i) to -inf. "
        "After softmax, future weights become 0.0, guaranteeing no future leakage.<br/>"
        "5. <b>Value Aggregation</b>: y = att @ V -> (B, nh, T, hs), transposed and reshaped back to (B, T, C), then passed through Linear(C, C) + Dropout.", bullet_style
    ))

    story.append(Paragraph("<b>C. Transformer Block & Pre-LayerNorm:</b>", h2_style))
    story.append(Paragraph(
        "• <b>Pre-LN</b>: <b>x = x + attn(ln1(x))</b> followed by <b>x = x + mlp(ln2(x))</b>.<br/>"
        "• <b>MLP</b>: Linear(C, 4C) -> GELU -> Linear(4C, C) -> Dropout. Attention mixes information across tokens; "
        "MLP processes each token's gathered representation independently.<br/>"
        "• <b>Final LN + Head</b>: ln_f(x) -> head(x) -> logits of shape <b>(B, T, vocab_size)</b>.", bullet_style
    ))

    # 4. Step 3: Training Loop
    story.append(Paragraph("4. Step 3 — Training Loop & Optimization (train.py)", h1_style))
    story.append(Paragraph(
        "• <b>Loss Function</b>: Cross-Entropy over flattened logits (B*T, vocab_size) and targets (B*T,).<br/>"
        "• <b>Optimizer</b>: AdamW (lr=1e-3, weight_decay=0.01) decouples L2 regularization from adaptive moment updates.<br/>"
        "• <b>LR Schedule (get_lr)</b>: Linear warmup for 100 steps (0 -> 1e-3), then cosine decay down to 10% of peak (1e-4).<br/>"
        "• <b>Gradient Clipping</b>: clip_grad_norm_(parameters, 1.0) prevents exploding gradients.<br/>"
        "• <b>Evaluation & Checkpointing</b>: Every 250 steps, switches to model.eval() + torch.no_grad(), averages loss over 50 batches, "
        "and saves the state_dict + config + chars to <b>microgpt.pt</b> whenever validation loss improves.", bullet_style
    ))

    # 5. Step 4: Inference
    story.append(Paragraph("5. Step 4 — Autoregressive Text Generation (generate)", h1_style))
    story.append(Paragraph(
        "1. Crop context to the last <b>block_size</b> (128) tokens: idx_cond = idx[:, -block_size:].<br/>"
        "2. Forward pass to get logits, take only the last time step: logits = logits[:, -1, :] / temperature.<br/>"
        "3. <b>Top-K Filtering</b>: Find the k-th largest logit and mask everything smaller to -inf.<br/>"
        "4. <b>Sampling</b>: probs = softmax(logits), next_id = torch.multinomial(probs, 1), append to idx, repeat.", bullet_style
    ))

    # 6. Step 5: Testing
    story.append(Paragraph("6. Step 5 — Unit Tests & Mathematical Proofs (test_model.py)", h1_style))
    story.append(Paragraph(
        "• <b>test_cannot_see_the_future</b>: Feeds sequence A (len 16) and sequence B (identical on 0..7, randomized on 8..15). "
        "Asserts logits[:, :8] are equal (atol=1e-5) and logits[:, 8:] differ. Proves causal mask works.<br/>"
        "• <b>test_starting_loss_is_about_ln_vocab_size</b>: Untrained weights (~N(0, 0.02)) produce near-uniform probabilities 1/|V|, "
        "so cross-entropy loss = -ln(1/|V|) = ln(|V|). For |V|=50, ln(50) = 3.912; for |V|=65, ln(65) = 4.174.", bullet_style
    ))

    story.append(PageBreak())

    # 7. Deep-Dive Interview Q&A
    story.append(Paragraph("7. Comprehensive Interview Q&A (Answer Anything)", h1_style))

    qas = [
        ("Q1: Walk me through the exact tensor shapes in a forward pass.",
         "Input idx: (B, T). Embeddings: (B, T, C). Inside Attention: Q, K, V are (B, nh, T, hs). "
         "Attention matrix Q@K^T is (B, nh, T, T). Output after head concat is (B, T, C). "
         "Final logits: (B, T, vocab_size)."),
        ("Q2: Why do we divide attention scores by sqrt(d_k)?",
         "If Q and K have unit variance, their dot product has variance d_k. For large d_k, dot products grow large in magnitude, "
         "pushing softmax into flat regions with near-zero gradients. Dividing by sqrt(d_k) restores unit variance."),
        ("Q3: Why Pre-LayerNorm instead of Post-LayerNorm?",
         "Post-LN (x = LN(x + Sublayer(x))) normalizes the main residual path, which can cause vanishing/exploding gradients in deep networks. "
         "Pre-LN (x = x + Sublayer(LN(x))) keeps a clean identity highway for gradients."),
        ("Q4: Why does initial loss equal ln(vocab_size)?",
         "At initialization, logits are ~0, so softmax outputs uniform probability 1/|V| for every token. "
         "Cross-entropy is -ln(1/|V|) = ln(|V|). For Shakespeare (|V|=65), ln(65) = 4.174."),
        ("Q5: What is weight tying and why use it?",
         "Sharing the same weight matrix between tok_emb and the output head. It reduces parameter count by |V|*C "
         "and enforces that semantically similar tokens have similar input and output representations."),
        ("Q6: How do Temperature and Top-K control generation?",
         "Temperature divides logits before softmax: T < 1 sharpens probabilities (more deterministic/safe), "
         "T > 1 flattens them (more random/creative). Top-K zeros out all tokens outside the top K most likely, "
         "preventing the model from sampling rare nonsense tokens."),
        ("Q7: Why use AdamW instead of standard Adam or SGD?",
         "Adam adapts learning rates per parameter using first and second moments. AdamW decouples weight decay "
         "from the gradient update, which regularizes weights properly unlike L2 penalty inside standard Adam."),
        ("Q8: How does microgpt differ from Karpathy's nanoGPT?",
         "microgpt is ~350 lines for learning/readability using character-level tokenization and explicit PyTorch attention. "
         "nanoGPT adds BPE tokenization (tiktoken), FlashAttention (F.scaled_dot_product_attention), torch.compile, "
         "bfloat16 mixed precision, DDP multi-GPU training, and GPT-2 checkpoint loading."),
    ]

    for q, a in qas:
        story.append(Paragraph(q, q_style))
        story.append(Paragraph(f"<b>Answer:</b> {a}", body_style))

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Generated {filename} ({os.path.getsize(filename)} bytes)")


if __name__ == "__main__":
    build_pdf()
