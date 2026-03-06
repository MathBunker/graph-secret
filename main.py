import os
import fitz  # 오류를 유발하던 외부 도구를 폐기하고, 이것 하나로 텍스트와 이미지를 모두 추출한다.
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import dash
from dash import dcc, html, Input, Output
import dash_cytoscape as cyto

# [설정] 파일 경로 지정
PDF_PATH = "secret_of_graph.pdf" 
ASSETS_DIR = "assets"
os.makedirs(ASSETS_DIR, exist_ok=True)

# (1) & (2) PDF 입력 및 그림 파일 변환 / 텍스트 추출
def process_pdf(pdf_path):
    print("PDF 분석 및 구조 이미지 변환을 시작한다...")
    page_texts = []
    
    doc = fitz.open(pdf_path)
    for i, page in enumerate(doc):
        # 텍스트 추출
        text = page.get_text("text").strip()
        page_texts.append(text if text else f"Page {i+1} no text")
        
        # 이미지 변환 (안정적인 PyMuPDF 엔진 사용)
        pix = page.get_pixmap(dpi=100)
        image_path = os.path.join(ASSETS_DIR, f"page_{i+1}.png")
        pix.save(image_path)
        
    print(f"총 {len(doc)}페이지의 텍스트 추출 및 이미지 변환 완료.")
    return page_texts

# (3) AI 분석을 통한 연관성 연결
def analyze_and_build_graph(page_texts):
    print("AI 모델로 페이지 간 기하학적 연관성을 분석한다...")
    model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2', device='cpu')
    embeddings = model.encode(page_texts)
    
    similarity_matrix = cosine_similarity(embeddings)
    
    nodes = []
    edges = []
    
    for i in range(len(page_texts)):
        nodes.append({'data': {'id': str(i+1), 'label': f'페이지 {i+1}'}})
        
    threshold = 0.6 
    for i in range(len(page_texts)):
        for j in range(i + 1, len(page_texts)):
            if similarity_matrix[i][j] > threshold:
                edges.append({'data': {'source': str(i+1), 'target': str(j+1)}})
                
    return nodes + edges

if os.path.exists(PDF_PATH):
    texts = process_pdf(PDF_PATH)
    graph_elements = analyze_and_build_graph(texts)
else:
    print(f"경고: {PDF_PATH} 파일을 찾을 수 없다.")
    graph_elements = []

# (4) & (5) 웹 기반 마인드맵 UI 구현
app = dash.Dash(__name__)

app.layout = html.Div(style={'display': 'flex', 'flex-direction': 'row', 'height': '100vh'}, children=[
    html.Div(style={'width': '60%', 'border-right': '2px solid #ccc'}, children=[
        html.H2("직관의 설계도 : 구조 연결망", style={'textAlign': 'center'}),
        cyto.Cytoscape(
            id='mindmap-graph',
            elements=graph_elements,
            layout={'name': 'cose'}, 
            style={'width': '100%', 'height': '90%'},
            stylesheet=[
                {'selector': 'node', 'style': {'label': 'data(label)', 'background-color': '#2c3e50', 'color': 'white'}},
                {'selector': 'edge', 'style': {'line-color': '#bdc3c7', 'width': 2}}
            ]
        )
    ]),
    
    html.Div(style={'width': '40%', 'padding': '20px', 'overflow': 'auto', 'textAlign': 'center'}, children=[
        html.H3("기하학적 구조 상세보기"),
        html.Div(id='page-info', children="좌측 마인드맵에서 원고 노드를 클릭해야 한다."),
        html.Img(id='page-image', style={'max-width': '100%', 'margin-top': '20px'})
    ])
])

@app.callback(
    [Output('page-info', 'children'),
     Output('page-image', 'src')],
    [Input('mindmap-graph', 'tapNodeData')]
)
def display_node_data(data):
    if data is None:
        return "노드를 클릭하면 구조적 설계도 이미지가 나타난다.", ""
    
    page_id = data['id']
    image_src = f"/assets/page_{page_id}.png"
    info_text = f"현재 선택된 설계도: {page_id} 페이지."
    return info_text, image_src

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=10000)