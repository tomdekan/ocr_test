"""
OCR Comparison Tool
Compare AWS Textract, Google Vision, and Azure Document Intelligence.

Usage:
    streamlit run app.py

Requirements:
    pip install streamlit boto3 google-cloud-vision azure-ai-documentintelligence pdf2image Pillow httpx

System requirement:
    poppler-utils (for pdf2image): apt-get install poppler-utils
"""

import streamlit as st
import tempfile
import base64
import json
import io
from pathlib import Path
from PIL import Image, ImageDraw
import pdf2image

# Page config
st.set_page_config(
    page_title="OCR Comparison Tool",
    page_icon="📄",
    layout="wide"
)

st.title("OCR Comparison Tool")
st.markdown("Compare AWS Textract, Google Vision, and Azure Document Intelligence on parts book pages.")

# Sidebar for credentials
with st.sidebar:
    st.header("API Credentials")
    
    st.subheader("AWS Textract")
    aws_access_key = st.text_input("AWS Access Key ID", type="password", key="aws_access")
    aws_secret_key = st.text_input("AWS Secret Access Key", type="password", key="aws_secret")
    aws_region = st.text_input("AWS Region", value="us-east-1", key="aws_region")
    
    st.subheader("Google Cloud Vision")
    st.markdown("Upload service account JSON or paste API key")
    google_creds_file = st.file_uploader("Service Account JSON", type=["json"], key="google_creds")
    google_api_key = st.text_input("Or API Key (simpler)", type="password", key="google_key")
    
    st.subheader("Azure Document Intelligence")
    azure_endpoint = st.text_input("Endpoint URL", placeholder="https://your-resource.cognitiveservices.azure.com/", key="azure_endpoint")
    azure_key = st.text_input("API Key", type="password", key="azure_key")


def pdf_to_images(pdf_bytes: bytes) -> list[Image.Image]:
    """Convert PDF bytes to list of PIL Images."""
    images = pdf2image.convert_from_bytes(pdf_bytes, dpi=200)
    return images


def image_to_base64(img: Image.Image, format: str = "PNG") -> str:
    """Convert PIL Image to base64 string."""
    buffer = io.BytesIO()
    img.save(buffer, format=format)
    return base64.b64encode(buffer.getvalue()).decode()


def draw_bounding_boxes(img: Image.Image, boxes: list[dict], color: str = "red") -> Image.Image:
    """
    Draw bounding boxes on image.
    boxes: list of dicts with 'text', 'box' (normalized 0-1 coords [x1,y1,x2,y2] or polygon)
    """
    img_copy = img.copy()
    draw = ImageDraw.Draw(img_copy)
    width, height = img_copy.size
    
    for item in boxes:
        box = item.get('box', [])
        text = item.get('text', '')[:30]
        box_color = item.get('color', color)
        
        if len(box) == 4:
            # Rectangle format [x1, y1, x2, y2] normalized
            x1, y1, x2, y2 = box
            coords = [x1 * width, y1 * height, x2 * width, y2 * height]
            draw.rectangle(coords, outline=box_color, width=2)
        elif len(box) == 8:
            # Polygon format [x1,y1,x2,y2,x3,y3,x4,y4] normalized
            polygon = [(box[i] * width, box[i+1] * height) for i in range(0, 8, 2)]
            draw.polygon(polygon, outline=box_color, width=2)
    
    return img_copy


# --- AWS Textract ---
def run_textract(img: Image.Image, access_key: str, secret_key: str, region: str, use_tables: bool = False) -> dict:
    """Run AWS Textract on image, return text and bounding boxes."""
    try:
        import boto3
    except ImportError:
        return {"error": "boto3 not installed. Run: pip install boto3"}
    
    if not access_key or not secret_key:
        return {"error": "AWS credentials not provided"}
    
    try:
        client = boto3.client(
            'textract',
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name=region
        )
        
        # Convert image to bytes
        buffer = io.BytesIO()
        img.save(buffer, format='PNG')
        image_bytes = buffer.getvalue()
        
        if use_tables:
            response = client.analyze_document(
                Document={'Bytes': image_bytes},
                FeatureTypes=['TABLES', 'FORMS']
            )
        else:
            response = client.detect_document_text(
                Document={'Bytes': image_bytes}
            )
        
        # Extract text and boxes
        full_text = []
        boxes = []
        tables = []
        
        for block in response.get('Blocks', []):
            if block['BlockType'] == 'LINE':
                text = block.get('Text', '')
                full_text.append(text)
                
                bbox = block.get('Geometry', {}).get('BoundingBox', {})
                if bbox:
                    x1 = bbox.get('Left', 0)
                    y1 = bbox.get('Top', 0)
                    x2 = x1 + bbox.get('Width', 0)
                    y2 = y1 + bbox.get('Height', 0)
                    boxes.append({
                        'text': text,
                        'box': [x1, y1, x2, y2],
                        'color': 'red'
                    })
            
            # Extract table info if using table detection
            elif block['BlockType'] == 'TABLE' and use_tables:
                bbox = block.get('Geometry', {}).get('BoundingBox', {})
                if bbox:
                    x1 = bbox.get('Left', 0)
                    y1 = bbox.get('Top', 0)
                    x2 = x1 + bbox.get('Width', 0)
                    y2 = y1 + bbox.get('Height', 0)
                    tables.append({
                        'text': f"TABLE",
                        'box': [x1, y1, x2, y2],
                        'color': 'blue'
                    })
        
        return {
            'text': '\n'.join(full_text),
            'boxes': boxes,
            'tables': tables,
            'raw_response': response
        }
        
    except Exception as e:
        return {"error": str(e)}


# --- Google Cloud Vision ---
def run_google_vision(img: Image.Image, creds_json: dict = None, api_key: str = None) -> dict:
    """Run Google Cloud Vision OCR on image."""
    
    if api_key:
        return run_google_vision_rest(img, api_key)
    elif creds_json:
        return run_google_vision_client(img, creds_json)
    else:
        return {"error": "Google credentials not provided (need either API key or service account JSON)"}


def run_google_vision_rest(img: Image.Image, api_key: str) -> dict:
    """Use Google Vision REST API with API key."""
    try:
        import httpx
    except ImportError:
        return {"error": "httpx not installed. Run: pip install httpx"}
    
    try:
        image_b64 = image_to_base64(img)
        
        url = f"https://vision.googleapis.com/v1/images:annotate?key={api_key}"
        
        payload = {
            "requests": [{
                "image": {"content": image_b64},
                "features": [{"type": "DOCUMENT_TEXT_DETECTION"}]
            }]
        }
        
        response = httpx.post(url, json=payload, timeout=60.0)
        response.raise_for_status()
        result = response.json()
        
        annotations = result.get('responses', [{}])[0]
        
        if 'error' in annotations:
            return {"error": annotations['error'].get('message', 'Unknown error')}
        
        full_text_annotation = annotations.get('fullTextAnnotation', {})
        full_text = full_text_annotation.get('text', '')
        
        # Get word-level boxes
        boxes = []
        img_width, img_height = img.size
        
        for page in full_text_annotation.get('pages', []):
            page_width = page.get('width', img_width)
            page_height = page.get('height', img_height)
            
            for block in page.get('blocks', []):
                for paragraph in block.get('paragraphs', []):
                    for word in paragraph.get('words', []):
                        word_text = ''.join([s.get('text', '') for s in word.get('symbols', [])])
                        bounding_box = word.get('boundingBox', {})
                        
                        # Try normalizedVertices first, fall back to vertices
                        vertices = bounding_box.get('normalizedVertices', [])
                        is_normalized = True
                        
                        if not vertices:
                            vertices = bounding_box.get('vertices', [])
                            is_normalized = False
                        
                        if len(vertices) == 4:
                            xs = [v.get('x', 0) for v in vertices]
                            ys = [v.get('y', 0) for v in vertices]
                            
                            # Convert pixel coords to normalized (0-1)
                            if not is_normalized:
                                xs = [x / page_width for x in xs]
                                ys = [y / page_height for y in ys]
                            
                            boxes.append({
                                'text': word_text,
                                'box': [min(xs), min(ys), max(xs), max(ys)],
                                'color': 'red'
                            })
        
        return {
            'text': full_text,
            'boxes': boxes,
            'raw_response': result
        }
        
    except Exception as e:
        return {"error": str(e)}


def run_google_vision_client(img: Image.Image, creds_json: dict) -> dict:
    """Use Google Vision client library with service account."""
    try:
        from google.cloud import vision
        from google.oauth2 import service_account
    except ImportError:
        return {"error": "google-cloud-vision not installed. Run: pip install google-cloud-vision"}
    
    try:
        credentials = service_account.Credentials.from_service_account_info(creds_json)
        client = vision.ImageAnnotatorClient(credentials=credentials)
        
        buffer = io.BytesIO()
        img.save(buffer, format='PNG')
        content = buffer.getvalue()
        
        image = vision.Image(content=content)
        response = client.document_text_detection(image=image)
        
        if response.error.message:
            return {"error": response.error.message}
        
        full_text = response.full_text_annotation.text if response.full_text_annotation else ""
        
        boxes = []
        for page in response.full_text_annotation.pages:
            for block in page.blocks:
                block_text = ""
                for paragraph in block.paragraphs:
                    for word in paragraph.words:
                        word_text = ''.join([s.text for s in word.symbols])
                        block_text += word_text + " "
                
                vertices = block.bounding_box.normalized_vertices
                if vertices:
                    xs = [v.x for v in vertices]
                    ys = [v.y for v in vertices]
                    boxes.append({
                        'text': block_text.strip()[:50],
                        'box': [min(xs), min(ys), max(xs), max(ys)],
                        'color': 'red'
                    })
        
        return {
            'text': full_text,
            'boxes': boxes,
            'raw_response': str(response)
        }
        
    except Exception as e:
        return {"error": str(e)}


# --- Azure Document Intelligence ---
def run_azure(img: Image.Image, endpoint: str, api_key: str, use_layout: bool = True) -> dict:
    """
    Run Azure Document Intelligence on image.
    use_layout=True uses prebuilt-layout (includes tables), False uses prebuilt-read (OCR only)
    """
    try:
        from azure.ai.documentintelligence import DocumentIntelligenceClient
        from azure.ai.documentintelligence.models import AnalyzeDocumentRequest
        from azure.core.credentials import AzureKeyCredential
    except ImportError:
        return {"error": "azure-ai-documentintelligence not installed. Run: pip install azure-ai-documentintelligence"}
    
    if not endpoint or not api_key:
        return {"error": "Azure endpoint and API key required"}
    
    try:
        # Clean up endpoint URL
        endpoint = endpoint.rstrip('/')
        
        client = DocumentIntelligenceClient(
            endpoint=endpoint,
            credential=AzureKeyCredential(api_key)
        )
        
        # Convert image to bytes
        buffer = io.BytesIO()
        img.save(buffer, format='PNG')
        image_bytes = buffer.getvalue()
        
        # Choose model
        model_id = "prebuilt-layout" if use_layout else "prebuilt-read"
        
        # Analyze document
        poller = client.begin_analyze_document(
            model_id=model_id,
            body=image_bytes,
            content_type="image/png"
        )
        
        result = poller.result()
        
        # Extract text
        full_text = result.content if result.content else ""
        
        # Extract line-level boxes
        boxes = []
        width, height = img.size
        
        for page in result.pages or []:
            page_width = page.width or 1
            page_height = page.height or 1
            
            for line in page.lines or []:
                text = line.content
                polygon = line.polygon  # List of x,y coordinates
                
                if polygon and len(polygon) >= 8:
                    # Normalize coordinates
                    xs = [polygon[i] / page_width for i in range(0, len(polygon), 2)]
                    ys = [polygon[i] / page_height for i in range(1, len(polygon), 2)]
                    boxes.append({
                        'text': text,
                        'box': [min(xs), min(ys), max(xs), max(ys)],
                        'color': 'red'
                    })
        
        # Extract tables if using layout model
        tables = []
        table_data = []
        
        if use_layout and result.tables:
            for table_idx, table in enumerate(result.tables):
                # Get table bounding region
                if table.bounding_regions:
                    for region in table.bounding_regions:
                        polygon = region.polygon
                        if polygon and len(polygon) >= 8:
                            page_info = result.pages[region.page_number - 1] if result.pages else None
                            p_width = page_info.width if page_info else 1
                            p_height = page_info.height if page_info else 1
                            
                            xs = [polygon[i] / p_width for i in range(0, len(polygon), 2)]
                            ys = [polygon[i] / p_height for i in range(1, len(polygon), 2)]
                            tables.append({
                                'text': f"TABLE {table_idx + 1} ({table.row_count}x{table.column_count})",
                                'box': [min(xs), min(ys), max(xs), max(ys)],
                                'color': 'blue'
                            })
                
                # Extract table cell data
                cells = []
                for cell in table.cells or []:
                    cells.append({
                        'row': cell.row_index,
                        'col': cell.column_index,
                        'text': cell.content,
                        'row_span': cell.row_span or 1,
                        'col_span': cell.column_span or 1
                    })
                
                table_data.append({
                    'rows': table.row_count,
                    'cols': table.column_count,
                    'cells': cells
                })
        
        return {
            'text': full_text,
            'boxes': boxes,
            'tables': tables,
            'table_data': table_data,
            'raw_response': result.as_dict() if hasattr(result, 'as_dict') else str(result)
        }
        
    except Exception as e:
        return {"error": str(e)}


# --- Main UI ---

# File upload
uploaded_file = st.file_uploader(
    "Upload a PDF or image",
    type=["pdf", "png", "jpg", "jpeg"],
    help="Upload a parts book page to compare OCR services"
)

# Options
col_opt1, col_opt2 = st.columns(2)
with col_opt1:
    use_table_detection = st.checkbox(
        "Enable table detection",
        value=True,
        help="AWS: analyze_document with TABLES. Azure: prebuilt-layout. Adds table bounding boxes (blue)."
    )
with col_opt2:
    show_boxes = st.checkbox("Show bounding boxes on images", value=True)

if uploaded_file:
    file_bytes = uploaded_file.read()
    
    if uploaded_file.type == "application/pdf":
        st.info("Converting PDF to images...")
        try:
            images = pdf_to_images(file_bytes)
            st.success(f"PDF has {len(images)} page(s)")
        except Exception as e:
            st.error(f"Error converting PDF: {e}")
            st.stop()
    else:
        images = [Image.open(io.BytesIO(file_bytes))]
    
    if len(images) > 1:
        page_num = st.selectbox(
            "Select page to analyze",
            range(1, len(images) + 1),
            format_func=lambda x: f"Page {x}"
        )
        current_image = images[page_num - 1]
    else:
        current_image = images[0]
    
    st.subheader("Original Document")
    st.image(current_image, use_container_width=True)
    
    if st.button("Run OCR Comparison", type="primary"):
        
        col1, col2, col3 = st.columns(3)
        
        # --- AWS Textract ---
        with col1:
            st.subheader("AWS Textract")
            with st.spinner("Running Textract..."):
                textract_result = run_textract(
                    current_image,
                    aws_access_key,
                    aws_secret_key,
                    aws_region,
                    use_tables=use_table_detection
                )
            
            if 'error' in textract_result:
                st.error(textract_result['error'])
            else:
                if show_boxes:
                    all_boxes = textract_result.get('boxes', []) + textract_result.get('tables', [])
                    if all_boxes:
                        annotated = draw_bounding_boxes(current_image, all_boxes)
                        st.image(annotated, caption="Red=text, Blue=tables", use_container_width=True)
                
                st.text_area(
                    "Extracted Text",
                    textract_result.get('text', ''),
                    height=400,
                    key="textract_text"
                )
                
                st.caption(f"Lines: {len(textract_result.get('boxes', []))}, Tables: {len(textract_result.get('tables', []))}")
                
                with st.expander("Raw Response"):
                    st.json(textract_result.get('raw_response', {}))
        
        # --- Google Vision ---
        with col2:
            st.subheader("Google Vision")
            with st.spinner("Running Google Vision..."):
                google_creds = None
                if google_creds_file:
                    google_creds_file.seek(0)
                    google_creds = json.load(google_creds_file)
                
                vision_result = run_google_vision(
                    current_image,
                    creds_json=google_creds,
                    api_key=google_api_key
                )
            
            if 'error' in vision_result:
                st.error(vision_result['error'])
            else:
                if show_boxes and vision_result.get('boxes'):
                    annotated = draw_bounding_boxes(current_image, vision_result['boxes'])
                    st.image(annotated, caption="Word bounding boxes", use_container_width=True)
                
                st.text_area(
                    "Extracted Text",
                    vision_result.get('text', ''),
                    height=400,
                    key="vision_text"
                )
                
                st.caption(f"Words detected: {len(vision_result.get('boxes', []))}")
                st.caption("Note: Google Vision doesn't have built-in table detection")
                
                with st.expander("Raw Response"):
                    st.text(str(vision_result.get('raw_response', {}))[:10000])
        
        # --- Azure Document Intelligence ---
        with col3:
            st.subheader("Azure Doc Intelligence")
            with st.spinner("Running Azure..."):
                azure_result = run_azure(
                    current_image,
                    azure_endpoint,
                    azure_key,
                    use_layout=use_table_detection
                )
            
            if 'error' in azure_result:
                st.error(azure_result['error'])
            else:
                if show_boxes:
                    all_boxes = azure_result.get('boxes', []) + azure_result.get('tables', [])
                    if all_boxes:
                        annotated = draw_bounding_boxes(current_image, all_boxes)
                        st.image(annotated, caption="Red=text, Blue=tables", use_container_width=True)
                
                st.text_area(
                    "Extracted Text",
                    azure_result.get('text', ''),
                    height=400,
                    key="azure_text"
                )
                
                st.caption(f"Lines: {len(azure_result.get('boxes', []))}, Tables: {len(azure_result.get('tables', []))}")
                
                # Show table structure if available
                if azure_result.get('table_data'):
                    with st.expander(f"Table Structure ({len(azure_result['table_data'])} tables)"):
                        for i, table in enumerate(azure_result['table_data']):
                            st.write(f"**Table {i+1}**: {table['rows']} rows x {table['cols']} columns")
                            # Show first few cells
                            cells_preview = table['cells'][:10]
                            for cell in cells_preview:
                                st.text(f"  [{cell['row']},{cell['col']}]: {cell['text'][:50]}")
                            if len(table['cells']) > 10:
                                st.text(f"  ... and {len(table['cells']) - 10} more cells")
                
                with st.expander("Raw Response"):
                    st.json(azure_result.get('raw_response', {}))


# Instructions
st.markdown("---")
st.markdown("""
### Setup Instructions

**AWS Textract:**
1. AWS Console > IAM > Create user with `AmazonTextractFullAccess`
2. Create access key, enter above

**Google Cloud Vision:**
1. Google Cloud Console > Enable "Cloud Vision API"
2. Create API key (or service account JSON for production)

**Azure Document Intelligence:**
1. Azure Portal > Create "Document Intelligence" resource
2. Copy endpoint URL and key from "Keys and Endpoint"

### Comparison Notes

| Feature | AWS Textract | Google Vision | Azure Doc Intelligence |
|---------|-------------|---------------|------------------------|
| Table detection | Yes (analyze_document) | No built-in | Yes (prebuilt-layout) |
| Form/KV extraction | Yes | No | Yes |
| Bounding boxes | Yes | Yes | Yes |
| Pricing (per 1K pages) | ~$1.50 | ~$1.50 | ~$1.50 |

For parts books with tables, Textract and Azure are likely better choices due to native table structure extraction.
""")
