from langchain_core.documents import Document
import os
import json
import re

# --------------------------------------------------

# Advertisement Detection

# --------------------------------------------------

def is_advertisement(text: str):


    ad_keywords = [

        # English
        "contact",
        "mobile",
        "computer",
        "service",
        "offer",
        "sale",
        "plot",
        "shop",
        "battery",
        "loan",
        "leasing",
        "dealership",
        "whatsapp",
        "maintenance",
        "amc",
        "ups",
        "marketing",
        "real estate",
        "flat",
        "booking",

        # Marathi
        "जाहिरात",
        "ऑफर",
        "सवलत",
        "बुकिंग",
        "कर्ज",
        "फ्लॅट",
        "प्लॉट",
        "मोबाइल",
        "सर्व्हिस",
        "खानावळ"
    ]

    text_lower = text.lower()

    matches = sum(
        1
        for word in ad_keywords
        if word.lower() in text_lower
    )

    return matches >= 3
   

    # --------------------------------------------------

    # Text Cleaning

    # --------------------------------------------------

def clean_text(text: str):

  
    if not text:
        return ""

    # URLs
    text = re.sub(
        r"https?://\S+",
        " ",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(
        r"www\.\S+",
        " ",
        text,
        flags=re.IGNORECASE
    )

    # Registration numbers
    text = re.sub(
        r"Reg\.\s*No\.[^\n]*",
        " ",
        text,
        flags=re.IGNORECASE
    )

    # Phone numbers
    text = re.sub(
        r"\b\d{8,12}\b",
        " ",
        text
    )

    # Common footer noise
    noise_patterns = [

        r"सर्व हक्क सुरक्षित.*",
        r"लेखी अनुमतीशिवाय.*",
        r"दूरध्वनी[:：]?.*",
        r"फॅक्स[:：]?.*",
        r"संपादक[:：]?.*",
        r"प्रकाशक[:：]?.*",
        r"Contact[:：]?.*",
    ]

    for pattern in noise_patterns:

        text = re.sub(
            pattern,
            " ",
            text,
            flags=re.IGNORECASE
        )

    # Remove noisy symbols
    text = re.sub(
        r"[=@#$%^&*_~`|<>\\]+",
        " ",
        text
    )

    # Keep Marathi + English + digits
    text = re.sub(
        r"[^\u0900-\u097FA-Za-z0-9०-९\s।,:;!?()\-\n]",
        " ",
        text
    )

    # Normalize whitespace
    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()
    

    # --------------------------------------------------

    # Split Large Newspaper Page

    # --------------------------------------------------

def split_page_sections(text):

    
    sections = re.split(
        r"(?:\n\s*\n|।\s{2,})",
        text
    )

    cleaned_sections = []

    for section in sections:

        section = section.strip()

        if len(section) < 250:
            continue

        if len(section.split()) < 40:
            continue

        cleaned_sections.append(section)

    # fallback
    if not cleaned_sections:
        cleaned_sections.append(text)

    return cleaned_sections
    

    # --------------------------------------------------

    # Load Documents

    # --------------------------------------------------

def load_documents(documents_path="documents"):

    
    documents = []

    print("\nLoading documents...")
    print("Documents path:", documents_path)

    if not os.path.exists(documents_path):

        raise FileNotFoundError(
            f"Documents folder not found: {documents_path}"
        )

    files = [
        file
        for file in os.listdir(documents_path)
        if file.endswith(".json")
    ]

    total_pages = 0
    skipped_pages = 0
    total_sections = 0

    print("Files found:", files)

    for file in files:

        file_path = os.path.join(
            documents_path,
            file
        )

        print(f"\nReading: {file}")

        try:

            with open(
                file_path,
                "r",
                encoding="utf-8"
            ) as f:

                data = json.load(f)

            source_pdf = data.get(
                "source_pdf",
                file
            )

            pages = data.get(
                "pages",
                []
            )

            print(
                f"Pages found: {len(pages)}"
            )

            total_pages += len(pages)

            for page in pages:

                text = page.get(
                    "text",
                    ""
                )

                confidence = page.get(
                    "confidence",
                    100
                )

                if confidence < 70:
                    skipped_pages += 1
                    continue

                text = clean_text(text)

                if len(text) < 300:
                    skipped_pages += 1
                    continue

                if is_advertisement(text):
                    skipped_pages += 1
                    continue

                sections = split_page_sections(text)

                for idx, section in enumerate(
                    sections,
                    start=1
                ):

                    documents.append(
                        Document(
                            page_content=section,
                            metadata={
                                "source": source_pdf,
                                "page": page.get(
                                    "page_number",
                                    0
                                ),
                                "section": idx,
                                "confidence": confidence,
                                "length": len(section)
                            }
                        )
                    )

                    total_sections += 1

        except Exception as e:

            print(
                f"Error reading {file}"
            )

            print(e)

    print("\n========== SUMMARY ==========")

    print("Total Pages:", total_pages)
    print("Skipped Pages:", skipped_pages)
    print("Sections Created:", total_sections)
    print("Documents Loaded:", len(documents))

    print("=============================\n")

    if documents:

        print(
            "\nFirst Document Preview:\n"
        )

        print(
            documents[0].page_content[:1000]
        )

    return documents

