# OCR Comparison Tool

Compare AWS Textract, Google Vision, and Azure Document Intelligence for extracting text from parts books.

## Feature Comparison

| Feature | AWS Textract | Google Vision | Azure Doc Intelligence |
|---------|-------------|---------------|------------------------|
| Table detection | Yes | No | Yes |
| Cell-level structure | Yes (row/col indices) | No | Yes (row/col indices) |
| Form/KV extraction | Yes | No | Yes |
| Bounding boxes | Yes | Yes | Yes |
| Pricing (per 1K pages) | ~$1.50 | ~$1.50 | ~$1.50 |

For parts books with tables, **Textract and Azure** are better suited because they return table cell structure (row/column indices), not just text positions.

## Setup

### System Dependencies

```bash
# Ubuntu/Debian - required for pdf2image
sudo apt-get install poppler-utils
```

### Python Dependencies

```bash
pip install -r requirements.txt
```

## API Credentials Setup

### AWS Textract

1. Go to AWS Console > IAM > Users
2. Create user or select existing
3. Attach policy: `AmazonTextractFullAccess`
4. Security credentials > Create access key
5. Copy Access Key ID and Secret Access Key

Docs: https://docs.aws.amazon.com/textract/latest/dg/getting-started.html

### Google Cloud Vision

**Option A: API Key (simpler, fine for testing)**
1. Google Cloud Console > APIs & Services > Library
2. Search "Cloud Vision API" and enable it
3. APIs & Services > Credentials > Create Credentials > API Key
4. (Recommended) Restrict key to Cloud Vision API only

**Option B: Service Account (for production)**
1. IAM & Admin > Service Accounts > Create
2. Grant role: Cloud Vision API User
3. Create key (JSON), download file

Docs: https://cloud.google.com/vision/docs/setup

### Azure Document Intelligence

1. Azure Portal > Create a resource
2. Search "Document Intelligence" (formerly Form Recognizer)
3. Create resource (select pricing tier - F0 is free tier)
4. Once deployed, go to resource > Keys and Endpoint
5. Copy Endpoint URL and either Key 1 or Key 2

Docs: https://learn.microsoft.com/en-us/azure/ai-services/document-intelligence/quickstarts/get-started-sdks-rest-api

## Running

```bash
streamlit run app.py
```

Opens at http://localhost:8501

## Pricing (as of late 2024, verify current rates)

| Service | Model | Approximate Cost |
|---------|-------|------------------|
| AWS Textract | DetectDocumentText | $1.50 per 1K pages |
| AWS Textract | AnalyzeDocument (tables) | $15 per 1K pages |
| Google Vision | Document Text Detection | $1.50 per 1K pages (first 1K free/month) |
| Azure | prebuilt-read | $1.50 per 1K pages |
| Azure | prebuilt-layout (tables) | $10 per 1K pages |

Note: Table detection is significantly more expensive than basic OCR.

Sources:
- https://aws.amazon.com/textract/pricing/
- https://cloud.google.com/vision/pricing
- https://azure.microsoft.com/en-us/pricing/details/ai-document-intelligence/

## For Your Parts Book Pipeline

If you're extracting parts from technical documents:

1. **OCR with table detection**: Textract or Azure to get structured table data
2. **LLM structuring**: Pass extracted tables to Claude/GPT to normalize into your schema

The key advantage of Textract/Azure for parts books is that they return table cells with row/column indices. This means you get:

```
Cell[0,0]: "Part Number"
Cell[0,1]: "Description"  
Cell[0,2]: "Qty"
Cell[1,0]: "P03941-01"
Cell[1,1]: "COMPRESSOR"
Cell[1,2]: "1"
```

Rather than just positional text that you'd need to reassemble into a table yourself.

## Limitations

- Google Vision lacks native table detection - you'd need to infer table structure from text positions
- All services may struggle with complex multi-column layouts or overlapping text on diagrams
- Handwritten annotations are handled with varying accuracy
- Very low-quality scans may need preprocessing (contrast, deskew)
