"""
OCR Comparison Tool
Compare AWS Textract, Google Vision, and Azure Document Intelligence.

Usage:
    streamlit run app.py

Requirements:
    pip install streamlit boto3 google-cloud-vision azure-ai-documentintelligence PyMuPDF Pillow httpx streamlit-local-storage
"""

import streamlit as st
import base64
import json
import io
import pandas as pd
from PIL import Image, ImageDraw
import fitz  # PyMuPDF
from streamlit_local_storage import LocalStorage

# Page config
st.set_page_config(
    page_title="OCR Comparison Tool",
    page_icon="📄",
    layout="wide"
)

# Initialize localStorage
local_storage = LocalStorage()

# Credential keys
CRED_KEYS = ['aws_access_key', 'aws_secret_key', 'aws_region', 'google_api_key', 'azure_endpoint', 'azure_key']
CRED_DEFAULTS = {
    'aws_access_key': '',
    'aws_secret_key': '',
    'aws_region': 'us-east-1',
    'google_api_key': '',
    'azure_endpoint': '',
    'azure_key': '',
}

# Load credentials from localStorage into session state
def load_credentials():
    """Load saved credentials from localStorage."""
    for key in CRED_KEYS:
        if f'cred_{key}' not in st.session_state:
            saved = local_storage.getItem(f'ocr_{key}')
            st.session_state[f'cred_{key}'] = saved if saved else CRED_DEFAULTS.get(key, '')

load_credentials()

# Save credential when changed
def save_credential(key: str):
    """Save credential to localStorage."""
    value = st.session_state.get(f'cred_{key}', '')
    local_storage.setItem(f'ocr_{key}', value)

st.title("OCR Comparison Tool")
st.markdown("Compare AWS Textract, Google Vision, and Azure Document Intelligence.")

# Sidebar for credentials
with st.sidebar:
    st.header("API Credentials")
    st.caption("Credentials are saved in your browser's local storage.")
    
    st.subheader("AWS Textract")
    aws_access_key = st.text_input(
        "AWS Access Key ID", 
        type="password", 
        value=st.session_state.get('cred_aws_access_key', ''),
        key="cred_aws_access_key",
        on_change=save_credential,
        args=("aws_access_key",)
    )
    aws_secret_key = st.text_input(
        "AWS Secret Access Key", 
        type="password", 
        value=st.session_state.get('cred_aws_secret_key', ''),
        key="cred_aws_secret_key",
        on_change=save_credential,
        args=("aws_secret_key",)
    )
    aws_region = st.text_input(
        "AWS Region", 
        value=st.session_state.get('cred_aws_region', 'us-east-1'),
        key="cred_aws_region",
        on_change=save_credential,
        args=("aws_region",)
    )
    
    st.subheader("Google Cloud Vision")
    google_creds_file = st.file_uploader("Service Account JSON", type=["json"], key="google_creds")
    google_api_key = st.text_input(
        "Or API Key (simpler)", 
        type="password", 
        value=st.session_state.get('cred_google_api_key', ''),
        key="cred_google_api_key",
        on_change=save_credential,
        args=("google_api_key",)
    )
    
    st.subheader("Azure Document Intelligence")
    azure_endpoint = st.text_input(
        "Endpoint URL", 
        placeholder="https://your-resource.cognitiveservices.azure.com/", 
        value=st.session_state.get('cred_azure_endpoint', ''),
        key="cred_azure_endpoint",
        on_change=save_credential,
        args=("azure_endpoint",)
    )
    azure_key = st.text_input(
        "API Key", 
        type="password", 
        value=st.session_state.get('cred_azure_key', ''),
        key="cred_azure_key",
        on_change=save_credential,
        args=("azure_key",)
    )


def pdf_to_images(pdf_bytes: bytes) -> list[Image.Image]:
    """Convert PDF bytes to list of PIL Images."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    images = []
    for page in doc:
        mat = fitz.Matrix(200 / 72, 200 / 72)
        pix = page.get_pixmap(matrix=mat)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        images.append(img)
    doc.close()
    return images


def image_to_base64(img: Image.Image, fmt: str = "PNG") -> str:
    """Convert PIL Image to base64 string."""
    buffer = io.BytesIO()
    img.save(buffer, format=fmt)
    return base64.b64encode(buffer.getvalue()).decode()


def draw_bounding_boxes(img: Image.Image, boxes: list[dict], color: str = "red") -> Image.Image:
    """Draw bounding boxes on image."""
    img_copy = img.copy()
    draw = ImageDraw.Draw(img_copy)
    width, height = img_copy.size
    
    for item in boxes:
        box = item.get('box', [])
        box_color = item.get('color', color)
        
        if len(box) == 4:
            x1, y1, x2, y2 = box
            coords = [x1 * width, y1 * height, x2 * width, y2 * height]
            draw.rectangle(coords, outline=box_color, width=2)
        elif len(box) == 8:
            polygon = [(box[i] * width, box[i+1] * height) for i in range(0, 8, 2)]
            draw.polygon(polygon, outline=box_color, width=2)
    
    return img_copy


# --- AWS Textract ---
def run_textract(img: Image.Image, access_key: str, secret_key: str, region: str, use_tables: bool = False) -> dict:
    """Run AWS Textract on image."""
    try:
        import boto3
    except ImportError:
        return {"error": "boto3 not installed"}
    
    if not access_key or not secret_key:
        return {"error": "AWS credentials not provided"}
    
    try:
        client = boto3.client(
            'textract',
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name=region
        )
        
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
                    boxes.append({'text': text, 'box': [x1, y1, x2, y2], 'color': 'red'})
            
            elif block['BlockType'] == 'TABLE' and use_tables:
                bbox = block.get('Geometry', {}).get('BoundingBox', {})
                if bbox:
                    x1 = bbox.get('Left', 0)
                    y1 = bbox.get('Top', 0)
                    x2 = x1 + bbox.get('Width', 0)
                    y2 = y1 + bbox.get('Height', 0)
                    tables.append({'text': 'TABLE', 'box': [x1, y1, x2, y2], 'color': 'blue'})
        
        return {
            'text': '\n'.join(full_text),
            'boxes': boxes,
            'tables': tables,
            'raw_response': response
        }
        
    except Exception as e:
        return {"error": str(e)}


# --- Google Cloud Vision ---
def run_google_vision(img: Image.Image, creds_json: dict | None = None, api_key: str | None = None) -> dict:
    """Run Google Cloud Vision OCR on image."""
    if api_key:
        return run_google_vision_rest(img, api_key)
    elif creds_json:
        return run_google_vision_client(img, creds_json)
    else:
        return {"error": "Google credentials not provided"}


def run_google_vision_rest(img: Image.Image, api_key: str) -> dict:
    """Use Google Vision REST API with API key."""
    try:
        import httpx
    except ImportError:
        return {"error": "httpx not installed"}
    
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
                        
                        vertices = bounding_box.get('normalizedVertices', [])
                        is_normalized = True
                        
                        if not vertices:
                            vertices = bounding_box.get('vertices', [])
                            is_normalized = False
                        
                        if len(vertices) == 4:
                            xs = [v.get('x', 0) for v in vertices]
                            ys = [v.get('y', 0) for v in vertices]
                            
                            if not is_normalized:
                                xs = [x / page_width for x in xs]
                                ys = [y / page_height for y in ys]
                            
                            boxes.append({
                                'text': word_text,
                                'box': [min(xs), min(ys), max(xs), max(ys)],
                                'color': 'red'
                            })
        
        return {'text': full_text, 'boxes': boxes, 'raw_response': result}
        
    except Exception as e:
        return {"error": str(e)}


def run_google_vision_client(img: Image.Image, creds_json: dict) -> dict:
    """Use Google Vision client library with service account."""
    try:
        from google.cloud import vision
        from google.oauth2 import service_account
    except ImportError:
        return {"error": "google-cloud-vision not installed"}
    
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
        
        return {'text': full_text, 'boxes': boxes, 'raw_response': str(response)}
        
    except Exception as e:
        return {"error": str(e)}


# --- Azure Document Intelligence ---
def run_azure(img: Image.Image, endpoint: str, api_key: str, use_layout: bool = True) -> dict:
    """Run Azure Document Intelligence on image."""
    try:
        from azure.ai.documentintelligence import DocumentIntelligenceClient
        from azure.core.credentials import AzureKeyCredential
    except ImportError:
        return {"error": "azure-ai-documentintelligence not installed"}
    
    if not endpoint or not api_key:
        return {"error": "Azure endpoint and API key required"}
    
    try:
        endpoint = endpoint.rstrip('/')
        client = DocumentIntelligenceClient(
            endpoint=endpoint,
            credential=AzureKeyCredential(api_key)
        )
        
        buffer = io.BytesIO()
        img.save(buffer, format='PNG')
        image_bytes = buffer.getvalue()
        
        model_id = "prebuilt-layout" if use_layout else "prebuilt-read"
        
        poller = client.begin_analyze_document(
            model_id=model_id,
            body=image_bytes,
            content_type="image/png"
        )
        
        result = poller.result()
        full_text = result.content if result.content else ""
        
        boxes = []
        for page in result.pages or []:
            page_width = page.width or 1
            page_height = page.height or 1
            
            for line in page.lines or []:
                text = line.content
                polygon = line.polygon
                
                if polygon and len(polygon) >= 8:
                    xs = [polygon[i] / page_width for i in range(0, len(polygon), 2)]
                    ys = [polygon[i] / page_height for i in range(1, len(polygon), 2)]
                    boxes.append({'text': text, 'box': [min(xs), min(ys), max(xs), max(ys)], 'color': 'red'})
        
        tables = []
        table_data = []
        
        if use_layout and result.tables:
            for table_idx, table in enumerate(result.tables):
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
                
                cells = []
                for cell in table.cells or []:
                    cells.append({
                        'row': cell.row_index,
                        'col': cell.column_index,
                        'text': cell.content,
                        'row_span': cell.row_span or 1,
                        'col_span': cell.column_span or 1
                    })
                
                table_data.append({'rows': table.row_count, 'cols': table.column_count, 'cells': cells})
        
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

# Initialize session state for OCR results
if 'ocr_results' not in st.session_state:
    st.session_state.ocr_results = None  # Will be dict: {page_idx: {service: result}}
if 'images' not in st.session_state:
    st.session_state.images = None
if 'current_page' not in st.session_state:
    st.session_state.current_page = 0

# File upload
uploaded_file = st.file_uploader(
    "Upload a PDF or image",
    type=["pdf", "png", "jpg", "jpeg"],
    help="Upload a document to compare OCR services"
)

# Options
col_opt1, col_opt2 = st.columns(2)
with col_opt1:
    use_table_detection = st.checkbox(
        "Enable table detection",
        value=True,
        help="AWS: analyze_document with TABLES. Azure: prebuilt-layout."
    )
with col_opt2:
    show_boxes = st.checkbox("Show bounding boxes on images", value=True)

if uploaded_file:
    # Check if file changed
    file_bytes = uploaded_file.read()
    file_hash = hash(file_bytes)
    
    if st.session_state.get('file_hash') != file_hash:
        st.session_state.file_hash = file_hash
        st.session_state.ocr_results = None
        st.session_state.current_page = 0
        
        if uploaded_file.type == "application/pdf":
            with st.spinner("Converting PDF to images..."):
                try:
                    st.session_state.images = pdf_to_images(file_bytes)
                    st.success(f"PDF has {len(st.session_state.images)} page(s)")
                except Exception as e:
                    st.error(f"Error converting PDF: {e}")
                    st.stop()
        else:
            st.session_state.images = [Image.open(io.BytesIO(file_bytes))]
    
    images = st.session_state.images
    num_pages = len(images)
    
    # Run OCR button
    if st.button("Run OCR on All Pages", type="primary"):
        st.session_state.ocr_results = {}
        
        # Get Google creds if uploaded
        google_creds = None
        if google_creds_file:
            google_creds_file.seek(0)
            google_creds = json.load(google_creds_file)
        
        progress = st.progress(0, text="Running OCR...")
        
        for page_idx, img in enumerate(images):
            progress.progress(
                (page_idx) / num_pages, 
                text=f"Processing page {page_idx + 1} of {num_pages}..."
            )
            
            page_results = {}
            
            # AWS Textract
            page_results['textract'] = run_textract(
                img, aws_access_key, aws_secret_key, aws_region, use_tables=use_table_detection
            )
            
            # Google Vision
            page_results['google'] = run_google_vision(
                img, creds_json=google_creds, api_key=google_api_key
            )
            
            # Azure
            page_results['azure'] = run_azure(
                img, azure_endpoint, azure_key, use_layout=use_table_detection
            )
            
            st.session_state.ocr_results[page_idx] = page_results
        
        progress.progress(1.0, text="Done!")
    
    # Page selector (always visible if multiple pages)
    if num_pages > 1:
        st.session_state.current_page = st.slider(
            "Page",
            min_value=1,
            max_value=num_pages,
            value=st.session_state.current_page + 1,
            format="Page %d"
        ) - 1
    
    current_page = st.session_state.current_page
    current_image = images[current_page]
    
    # Display results
    if st.session_state.ocr_results and current_page in st.session_state.ocr_results:
        results = st.session_state.ocr_results[current_page]
        textract_result = results['textract']
        vision_result = results['google']
        azure_result = results['azure']
        
        st.subheader(f"Page {current_page + 1} of {num_pages}")
        
        # Tabs for different comparison views
        tab_text, tab_images, tab_tables = st.tabs(["Text Comparison", "Image Comparison", "Table Comparison"])
        
        # --- TAB 1: Text Comparison (3-column) ---
        with tab_text:
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("**AWS Textract**")
                if 'error' in textract_result:
                    st.error(textract_result['error'])
                else:
                    st.text_area(
                        "Extracted Text",
                        textract_result.get('text', ''),
                        height=400,
                        key=f"textract_text_{current_page}"
                    )
                    st.caption(f"Lines: {len(textract_result.get('boxes', []))}, Tables: {len(textract_result.get('tables', []))}")
            
            with col2:
                st.markdown("**Google Vision**")
                if 'error' in vision_result:
                    st.error(vision_result['error'])
                else:
                    st.text_area(
                        "Extracted Text",
                        vision_result.get('text', ''),
                        height=400,
                        key=f"vision_text_{current_page}"
                    )
                    st.caption(f"Words: {len(vision_result.get('boxes', []))}")
            
            with col3:
                st.markdown("**Azure Doc Intelligence**")
                if 'error' in azure_result:
                    st.error(azure_result['error'])
                else:
                    st.text_area(
                        "Extracted Text",
                        azure_result.get('text', ''),
                        height=400,
                        key=f"azure_text_{current_page}"
                    )
                    st.caption(f"Lines: {len(azure_result.get('boxes', []))}, Tables: {len(azure_result.get('tables', []))}")
        
        # --- TAB 2: Large Side-by-Side Image Comparison ---
        with tab_images:
            st.markdown("Select two services to compare bounding boxes side-by-side:")
            
            img_col1, img_col2 = st.columns(2)
            
            with img_col1:
                left_service = st.selectbox(
                    "Left image",
                    ["Original", "AWS Textract", "Google Vision", "Azure"],
                    index=1,
                    key="left_service"
                )
            
            with img_col2:
                right_service = st.selectbox(
                    "Right image",
                    ["Original", "AWS Textract", "Google Vision", "Azure"],
                    index=3,
                    key="right_service"
                )
            
            def get_annotated_image(service: str) -> Image.Image:
                if service == "Original":
                    return current_image
                elif service == "AWS Textract":
                    if 'error' not in textract_result:
                        boxes = textract_result.get('boxes', []) + textract_result.get('tables', [])
                        if boxes:
                            return draw_bounding_boxes(current_image, boxes)
                    return current_image
                elif service == "Google Vision":
                    if 'error' not in vision_result and vision_result.get('boxes'):
                        return draw_bounding_boxes(current_image, vision_result['boxes'])
                    return current_image
                elif service == "Azure":
                    if 'error' not in azure_result:
                        boxes = azure_result.get('boxes', []) + azure_result.get('tables', [])
                        if boxes:
                            return draw_bounding_boxes(current_image, boxes)
                    return current_image
                return current_image
            
            left_img = get_annotated_image(left_service)
            right_img = get_annotated_image(right_service)
            
            compare_col1, compare_col2 = st.columns(2)
            
            with compare_col1:
                st.markdown(f"**{left_service}**")
                st.image(left_img, use_container_width=True)
            
            with compare_col2:
                st.markdown(f"**{right_service}**")
                st.image(right_img, use_container_width=True)
            
            st.caption("Red = text bounding boxes, Blue = table bounding boxes")
        
        # --- TAB 3: Table Comparison ---
        with tab_tables:
            st.markdown("Compare table detection between AWS Textract and Azure (Google Vision doesn't support table detection)")
            
            table_col1, table_col2 = st.columns(2)
            
            # AWS Textract tables
            with table_col1:
                st.markdown("**AWS Textract Tables**")
                if 'error' in textract_result:
                    st.error(textract_result['error'])
                else:
                    textract_tables = textract_result.get('tables', [])
                    if textract_tables:
                        # Show image with only table boxes
                        table_img = draw_bounding_boxes(current_image, textract_tables, color='blue')
                        st.image(table_img, use_container_width=True)
                        st.info(f"Detected {len(textract_tables)} table(s)")
                        
                        # Extract table data from raw response
                        raw = textract_result.get('raw_response', {})
                        blocks = raw.get('Blocks', [])
                        
                        # Build table structure from blocks
                        table_blocks = [b for b in blocks if b.get('BlockType') == 'TABLE']
                        cell_blocks = {b['Id']: b for b in blocks if b.get('BlockType') == 'CELL' and 'Id' in b}
                        word_blocks = {b['Id']: b for b in blocks if b.get('BlockType') == 'WORD' and 'Id' in b}
                        
                        for t_idx, table_block in enumerate(table_blocks):
                            with st.expander(f"Table {t_idx + 1} structure"):
                                cells_data = []
                                for rel in table_block.get('Relationships', []):
                                    if rel.get('Type') == 'CHILD':
                                        for child_id in rel.get('Ids', []):
                                            if child_id in cell_blocks:
                                                cell = cell_blocks[child_id]
                                                row = cell.get('RowIndex', 0)
                                                col = cell.get('ColumnIndex', 0)
                                                # Get cell text
                                                cell_text = ""
                                                for c_rel in cell.get('Relationships', []):
                                                    if c_rel.get('Type') == 'CHILD':
                                                        for w_id in c_rel.get('Ids', []):
                                                            if w_id in word_blocks:
                                                                cell_text += word_blocks[w_id].get('Text', '') + " "
                                                cells_data.append({
                                                    'row': row,
                                                    'col': col,
                                                    'text': cell_text.strip()
                                                })
                                
                                if cells_data:
                                    # Find dimensions
                                    max_row = max(c['row'] for c in cells_data) if cells_data else 0
                                    max_col = max(c['col'] for c in cells_data) if cells_data else 0
                                    st.write(f"Size: {max_row} rows x {max_col} columns")
                                    
                                    # Build and display as dataframe
                                    grid = [["" for _ in range(max_col)] for _ in range(max_row)]
                                    for c in cells_data:
                                        if c['row'] > 0 and c['col'] > 0:
                                            grid[c['row']-1][c['col']-1] = c['text']
                                    df = pd.DataFrame(grid)
                                    st.dataframe(df, use_container_width=True)
                                else:
                                    st.write("Could not extract cell data")
                    else:
                        st.image(current_image, use_container_width=True)
                        st.warning("No tables detected")
            
            # Azure tables
            with table_col2:
                st.markdown("**Azure Doc Intelligence Tables**")
                if 'error' in azure_result:
                    st.error(azure_result['error'])
                else:
                    azure_tables = azure_result.get('tables', [])
                    azure_table_data = azure_result.get('table_data', [])
                    
                    if azure_tables:
                        # Show image with only table boxes
                        table_img = draw_bounding_boxes(current_image, azure_tables, color='blue')
                        st.image(table_img, use_container_width=True)
                        st.info(f"Detected {len(azure_tables)} table(s)")
                        
                        for t_idx, table in enumerate(azure_table_data):
                            with st.expander(f"Table {t_idx + 1} structure"):
                                st.write(f"Size: {table['rows']} rows x {table['cols']} columns")
                                
                                # Build dataframe from cells
                                grid = [["" for _ in range(table['cols'])] for _ in range(table['rows'])]
                                for cell in table['cells']:
                                    r, c = cell['row'], cell['col']
                                    if 0 <= r < table['rows'] and 0 <= c < table['cols']:
                                        grid[r][c] = cell['text']
                                df = pd.DataFrame(grid)
                                st.dataframe(df, use_container_width=True)
                    else:
                        st.image(current_image, use_container_width=True)
                        st.warning("No tables detected")
            
            # Summary comparison
            st.markdown("---")
            st.markdown("**Summary**")
            summary_data = {
                "Service": ["AWS Textract", "Azure Doc Intelligence"],
                "Tables Found": [
                    len(textract_result.get('tables', [])) if 'error' not in textract_result else "Error",
                    len(azure_result.get('tables', [])) if 'error' not in azure_result else "Error"
                ]
            }
            st.table(pd.DataFrame(summary_data))
        
        # Raw responses in expanders at the bottom
        with st.expander("Raw Responses"):
            raw_col1, raw_col2, raw_col3 = st.columns(3)
            with raw_col1:
                st.markdown("**AWS Textract**")
                if 'error' not in textract_result:
                    st.json(textract_result.get('raw_response', {}))
            with raw_col2:
                st.markdown("**Google Vision**")
                if 'error' not in vision_result:
                    st.text(str(vision_result.get('raw_response', {}))[:10000])
            with raw_col3:
                st.markdown("**Azure**")
                if 'error' not in azure_result:
                    st.json(azure_result.get('raw_response', {}))
    
    else:
        # No results yet - show original image
        st.subheader(f"Page {current_page + 1} of {num_pages}")
        st.image(current_image, use_container_width=True)
        st.info("Click 'Run OCR on All Pages' to process the document.")

# Instructions
st.markdown("---")
with st.expander("Setup Instructions"):
    st.markdown("""
**AWS Textract:**
1. AWS Console > IAM > Create user with `AmazonTextractFullAccess`
2. Create access key, enter in sidebar

**Google Cloud Vision:**
1. Google Cloud Console > Enable "Cloud Vision API"
2. Create API key (or service account JSON)

**Azure Document Intelligence:**
1. Azure Portal > Create "Document Intelligence" resource
2. Copy endpoint URL and key from "Keys and Endpoint"

| Feature | AWS Textract | Google Vision | Azure Doc Intelligence |
|---------|-------------|---------------|------------------------|
| Table detection | Yes | No | Yes |
| Form extraction | Yes | No | Yes |
| Pricing (per 1K) | ~$1.50 | ~$1.50 | ~$1.50 |
""")
