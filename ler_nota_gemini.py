import google.generativeai as genai
import base64, json
from pdf2image import convert_from_path
import io
from dotenv import load_dotenv
import os

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

def pdf_to_image(pdf_path: str):
    images = convert_from_path(pdf_path, dpi=200)
    buffer = io.BytesIO()
    images[0].save(buffer, format="PNG")
    buffer.seek(0)
    return buffer

def extract_nota_fiscal(pdf_path: str) -> dict:
    model = genai.GenerativeModel("gemini-2.0-flash")
    
    image_data = pdf_to_image(pdf_path)
    
    prompt = """
    Extraia todos os dados desta nota fiscal brasileira e retorne 
    APENAS um JSON válido, sem texto adicional, no formato:
    {
        "estabelecimento": {"nome": "", "cnpj": "", "endereco": ""},
        "nota": {"numero": "", "emissao": "", "protocolo": ""},
        "itens": [
            {
                "seq": 1,
                "descricao": "",
                "quantidade": 0.0,
                "unidade": "",
                "valor_unitario": 0.0,
                "desconto": 0.0,
                "total": 0.0
            }
        ],
        "totais": {
            "qtd_itens": 0,
            "valor_total": 0.0,
            "desconto_total": 0.0,
            "forma_pagamento": ""
        }
    }
    """
    
    import PIL.Image
    img = PIL.Image.open(image_data)
    
    response = model.generate_content([prompt, img])
    
    raw = response.text
    clean = raw.replace("```json", "").replace("```", "").strip()
    return json.loads(clean)

resultado = extract_nota_fiscal("nota_rosalina.pdf")
print(json.dumps(resultado, indent=2, ensure_ascii=False))