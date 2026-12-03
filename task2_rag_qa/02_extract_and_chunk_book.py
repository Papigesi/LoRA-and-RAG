import re
import json
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from tqdm import tqdm


BASE_DIR = Path(__file__).resolve().parent

BOOKS_DIR = BASE_DIR / "data" / "books"

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

CLEAN_BLOCKS_OUTPUT = OUTPUT_DIR / "history_clean_blocks.jsonl"
CHUNKS_OUTPUT = OUTPUT_DIR / "history_chunks.jsonl"
SKIPPED_BLOCKS_OUTPUT = OUTPUT_DIR / "history_skipped_blocks.jsonl"


BOOKS = [
    {
        "path": BOOKS_DIR / "tarih_9.pdf",
        "source_name": "MEB Tarih 9 Ders Kitabı"
    },
    {
        "path": BOOKS_DIR / "tarih_10.pdf",
        "source_name": "MEB Tarih 10 Ders Kitabı"
    },
    {
        "path": BOOKS_DIR / "tarih_11.pdf",
        "source_name": "MEB Tarih 11 Ders Kitabı"
    },
    {
        "path": BOOKS_DIR / "inkilap_12.pdf",
        "source_name": "MEB T.C. İnkılap Tarihi ve Atatürkçülük 12 Ders Kitabı"
    }
]

QUESTION_OR_ACTIVITY_KEYWORDS = [
    "cevaplayınız",
    "cevaplayarak",
    "açıklayınız",
    "belirtiniz",
    "söyleyiniz",
    "söylersiniz",
    "yorumlayınız",
    "tartışınız",
    "yazınız",
    "çiziniz",
    "oluşturunuz",
    "inceleyiniz",
    "değerlendiriniz",
    "karşılaştırınız",
    "gerekçeleriyle",
    "paylaşınız",
    "araştırınız",
    "işaretleyiniz",
    "eşleştiriniz",
    "boşlukları doldurunuz",
    "boş bırakılan yerlere",
    "aşağıdaki soruları",
    "aşağıdaki ifadelerden",
    "aşağıdaki cümlelerde",
    "çoktan seçmeli",
    "ölçme ve değerlendirme",
    "ünite değerlendirme",
    "değerlendirme soruları",
    "hazırlık çalışmaları",
    "sıra sizde",
    "etkinlik",
    "yazıyorum",
    "okuyorum",
    "araştıralım",
    "uygulama adımları",
    "öğretmeninizin rehberliğinde",
    "görsel okuma",
    "görsel analizi",
    "görselden yararlanarak",
    "cevap anahtarı"
]


def clean_text(text: str) -> str:
    text = text.replace("\r", "\n")
    text = text.replace("\u00ad", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text, flags=re.UNICODE)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    lines = []
    for line in text.splitlines():
        line = line.strip()

        if not line:
            continue

        # Pure page number
        if re.fullmatch(r"\d{1,4}", line):
            continue

        # Very short decorative lines
        if len(line) <= 2:
            continue

        lines.append(line)

    text = "\n".join(lines)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)

    return text.strip()


def block_to_text(block) -> str:
    lines = []

    for line in block.get("lines", []):
        spans = line.get("spans", [])
        line_text = " ".join(span.get("text", "") for span in spans)
        line_text = line_text.strip()

        if line_text:
            lines.append(line_text)

    return clean_text("\n".join(lines))


def count_sentences(text: str) -> int:
    return len(re.findall(r"[.!?]", text))


def count_options(text: str) -> int:
    return len(re.findall(r"\b[A-E]\)", text))


def count_numbered_questions(text: str) -> int:
    return len(re.findall(r"(^|\n)\s*\d{1,2}\.", text))


def count_question_marks(text: str) -> int:
    return text.count("?")


def is_mostly_dotted_filler(text: str) -> bool:
    dot_count = text.count(".")
    if dot_count < 50:
        return False

    longest_dot_run = max((len(match.group(0)) for match in re.finditer(r"\.{10,}", text)), default=0)
    dot_ratio = dot_count / max(len(text), 1)

    return longest_dot_run >= 50 and dot_ratio >= 0.35


def keyword_hit_count(text: str) -> int:
    lower_text = text.lower()
    return sum(1 for kw in QUESTION_OR_ACTIVITY_KEYWORDS if kw in lower_text)


def is_probably_question_or_activity_block(text: str) -> bool:
    lower_text = text.lower()
    hits = keyword_hit_count(text)
    option_count = count_options(text)
    numbered_question_count = count_numbered_questions(text)
    question_mark_count = count_question_marks(text)

    # Very clear multiple-choice block
    if option_count >= 4:
        return True

    # Many numbered questions
    if numbered_question_count >= 3 and hits >= 1:
        return True

    # Textbook activity pages often contain several numbered open-ended prompts
    # without multiple-choice options.
    if numbered_question_count >= 2 and question_mark_count >= 2:
        return True

    if question_mark_count >= 3 and hits >= 1:
        return True

    # Short instruction-like block
    if hits >= 1 and len(text) < 450:
        return True

    # Blocks ending with common instruction verbs
    instruction_endings = [
        "cevaplayınız.",
        "açıklayınız.",
        "belirtiniz.",
        "söyleyiniz.",
        "söylersiniz.",
        "yorumlayınız.",
        "tartışınız.",
        "yazınız.",
        "çiziniz.",
        "oluşturunuz.",
        "inceleyiniz.",
        "değerlendiriniz.",
        "karşılaştırınız.",
        "paylaşınız.",
        "araştırınız.",
        "işaretleyiniz.",
        "eşleştiriniz.",
    ]

    if any(lower_text.endswith(ending) for ending in instruction_endings):
        return True

    return False


def is_informative_history_block(text: str) -> bool:
    if len(text) < 120:
        return False

    if is_mostly_dotted_filler(text):
        return False

    if is_probably_question_or_activity_block(text):
        return False

    sentence_count = count_sentences(text)

    # Long paragraph with several sentences is likely useful
    if len(text) >= 300 and sentence_count >= 2:
        return True

    # Medium paragraph can also be useful
    if len(text) >= 180 and sentence_count >= 2 and keyword_hit_count(text) == 0:
        return True

    return False


def extract_useful_blocks_from_pdf(pdf_path: str, source_name: str):
    import fitz

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    doc = fitz.open(pdf_path)

    kept_blocks = []
    skipped_blocks = []

    for page_index in tqdm(range(len(doc)), desc=f"Extracting {pdf_path.name}"):
        page_number = page_index + 1
        if page_number <= 14:
            continue
        
        page = doc[page_index]

        page_dict = page.get_text("dict")
        blocks = page_dict.get("blocks", [])

        for block_index, block in enumerate(blocks):
            # type 0 = text block, type 1 = image block
            if block.get("type") != 0:
                continue

            text = block_to_text(block)

            if not text:
                continue

            metadata = {
                "source": source_name,
                "file_name": pdf_path.name,
                "page": page_index + 1,
                "block_index": block_index
            }

            if is_informative_history_block(text):
                kept_blocks.append({
                    "text": text,
                    "metadata": metadata
                })
            else:
                skipped_blocks.append({
                    "text": text,
                    "metadata": {
                        **metadata,
                        "reason": "not_informative_or_activity_like"
                    }
                })

    return kept_blocks, skipped_blocks


def create_chunks(clean_blocks):
    page_groups = {}

    for block in clean_blocks:
        meta = block["metadata"]
        key = (meta["source"], meta["file_name"], meta["page"])

        if key not in page_groups:
            page_groups[key] = {
                "texts": [],
                "metadata": {
                    "source": meta["source"],
                    "file_name": meta["file_name"],
                    "page": meta["page"]
                }
            }

        page_groups[key]["texts"].append(block["text"])

    page_docs = []

    for key, value in page_groups.items():
        page_text = "\n\n".join(value["texts"]).strip()

        if len(page_text) < 120:
            continue

        page_docs.append({
            "text": page_text,
            "metadata": value["metadata"]
        })

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""]
    )

    chunks = []
    global_chunk_id = 0

    for doc in tqdm(page_docs, desc="Chunking clean page docs"):
        split_texts = splitter.split_text(doc["text"])

        for local_chunk_id, chunk_text in enumerate(split_texts):
            chunk_text = chunk_text.strip()

            if len(chunk_text) < 120:
                continue

            chunks.append({
                "chunk_id": global_chunk_id,
                "text": chunk_text,
                "metadata": {
                    **doc["metadata"],
                    "local_chunk_id": local_chunk_id
                }
            })

            global_chunk_id += 1

    return chunks


def save_jsonl(records, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    all_kept_blocks = []
    all_skipped_blocks = []

    for book in BOOKS:
        kept, skipped = extract_useful_blocks_from_pdf(
            pdf_path=book["path"],
            source_name=book["source_name"]
        )

        print(f"\n{book['source_name']}")
        print(f"  Kept blocks: {len(kept)}")
        print(f"  Skipped blocks: {len(skipped)}")

        all_kept_blocks.extend(kept)
        all_skipped_blocks.extend(skipped)

    save_jsonl(all_kept_blocks, CLEAN_BLOCKS_OUTPUT)
    save_jsonl(all_skipped_blocks, SKIPPED_BLOCKS_OUTPUT)

    chunks = create_chunks(all_kept_blocks)
    save_jsonl(chunks, CHUNKS_OUTPUT)

    print("\nFinal summary")
    print(f"Total kept blocks: {len(all_kept_blocks)}")
    print(f"Total skipped blocks: {len(all_skipped_blocks)}")
    print(f"Total chunks: {len(chunks)}")

    if chunks:
        print("\nSample chunk:")
        print("-" * 80)
        print(chunks[0]["text"][:1200])
        print("-" * 80)
        print(chunks[0]["metadata"])


if __name__ == "__main__":
    main()
