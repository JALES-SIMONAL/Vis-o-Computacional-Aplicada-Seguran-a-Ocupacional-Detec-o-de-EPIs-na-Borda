import os
from google.colab import drive

# 1. Montar o Google Drive (onde o modelo será salvo)
print("Conectando ao Google Drive...")
drive.mount('/content/drive')

# 2. Configurar as credenciais do Kaggle (Substitua com suas credenciais)
os.environ['KAGGLE_USERNAME'] = "SEU_USUARIO_KAGGLE_AQUI"
os.environ['KAGGLE_KEY'] = "SUA_CHAVE_API_KAGGLE_AQUI"

# 3. Instalar dependências
print("Instalando a biblioteca do YOLOv8 e dependências...")
!pip install -q kaggle ultralytics

# 4. Baixar e descompactar o dataset original
print("Baixando o dataset do Kaggle...")
!kaggle datasets download -d mugheesahmad/sh17-dataset-for-ppe-detection

print("Descompactando os arquivos do dataset...")
!unzip -q sh17-dataset-for-ppe-detection.zip -d dataset_ppe_original

print("Configuração inicial concluída com sucesso!")


import os
import shutil
import glob
import random

base_dir_orig = '/content/dataset_ppe_original'
base_dir_filtrado = '/content/dataset_maos_luvas'

# 1. Limpar e recriar as pastas de destino para evitar mistura de arquivos
if os.path.exists(base_dir_filtrado):
    shutil.rmtree(base_dir_filtrado)

for split in ['train', 'val']:
    os.makedirs(os.path.join(base_dir_filtrado, split, 'images'), exist_ok=True)
    os.makedirs(os.path.join(base_dir_filtrado, split, 'labels'), exist_ok=True)

# 2. Encontrar todas as imagens no dataset original (busca recursiva)
todas_imagens = glob.glob(f'{base_dir_orig}/**/*.jpg', recursive=True) + \
                glob.glob(f'{base_dir_orig}/**/*.jpeg', recursive=True) + \
                glob.glob(f'{base_dir_orig}/**/*.png', recursive=True)

contador_train = 0
contador_val = 0

print(f"Buscando labels para {len(todas_imagens)} imagens encontradas...")

for img_path in todas_imagens:
    nome_base = os.path.splitext(os.path.basename(img_path))[0]

    # Deduzir onde está o arquivo de label correspondente
    lbl_path = img_path.replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt'

    # Tenta padrão 2: label na mesma pasta da imagem
    if not os.path.exists(lbl_path):
        lbl_path = os.path.splitext(img_path)[0] + '.txt'

    if not os.path.exists(lbl_path):
        continue # Pula se não achar o label

    # Ler as anotações
    with open(lbl_path, 'r') as f:
        anotacoes = f.readlines()

    novas_anotacoes = []
    for anotacao in anotacoes:
        partes = anotacao.strip().split()
        if not partes: continue
        classe_id = int(partes[0])

        # Filtrar as classes da sua lista:
        # ID 8 (Mãos) -> vira 0
        # ID 9 (Luvas) -> vira 1
        if classe_id == 8:
            partes[0] = '0'
            novas_anotacoes.append(" ".join(partes) + "\n")
        elif classe_id == 9:
            partes[0] = '1'
            novas_anotacoes.append(" ".join(partes) + "\n")

    # Se a imagem tem mãos ou luvas, salvamos no novo dataset
    if novas_anotacoes:
        # Divisão aleatória: 80% para treino, 20% para validação
        is_train = random.random() < 0.8
        split = 'train' if is_train else 'val'

        img_dst = os.path.join(base_dir_filtrado, split, 'images', os.path.basename(img_path))
        lbl_dst = os.path.join(base_dir_filtrado, split, 'labels', nome_base + '.txt')

        shutil.copy(img_path, img_dst)
        with open(lbl_dst, 'w') as f_new_lbl:
            f_new_lbl.writelines(novas_anotacoes)

        if is_train: contador_train += 1
        else: contador_val += 1

print(f"✅ Filtro concluído! Imagens com mãos/luvas salvas:")
print(f"   - Treino: {contador_train} imagens")
print(f"   - Validação: {contador_val} imagens")

# 3. Criar o data.yaml final
yaml_content = f"""train: {os.path.join(base_dir_filtrado, 'train', 'images')}
val: {os.path.join(base_dir_filtrado, 'val', 'images')}

nc: 2
names: ['Hands', 'Gloves']
"""

yaml_path = os.path.join(base_dir_filtrado, 'data.yaml')
with open(yaml_path, 'w') as f:
    f.write(yaml_content)

print(f"\n🚀 Dataset filtrado com sucesso! Arquivo data.yaml criado em: {yaml_path}")



from ultralytics import YOLO

# Carregar o YOLOv8 Nano (mais rápido e leve)
model = YOLO('yolov8n.pt')

# Iniciar o treinamento por 100 épocas
resultados = model.train(
    data='/content/dataset_maos_luvas/data.yaml',
    epochs=100,                                   
    imgsz=640,
    batch=16,
    device=0,                                     # Garante o uso da GPU do Colab
    cache=True,                                   # Carrega imagens na RAM para agilizar o treino
    workers=8,                                    # Usa múltiplos núcleos para carregar os dados
    project='/content/drive/MyDrive/YOLO_Treinamentos', # Salva direto no seu Drive!
    name='modelo_maos_luvas'
)



from IPython.display import display, Javascript
from google.colab.output import eval_js
from base64 import b64decode
import cv2
from google.colab.patches import cv2_imshow
from ultralytics import YOLO

# Função para capturar imagem da webcam via JavaScript
def tirar_foto(filename='foto_teste.jpg', quality=0.8):
    js = Javascript('''
    async function takePhoto(quality) {
      const div = document.createElement('div');
      const capture = document.createElement('button');
      capture.textContent = 'Capturar';
      div.appendChild(capture);

      const video = document.createElement('video');
      video.style.display = 'block';
      const stream = await navigator.mediaDevices.getUserMedia({video: true});

      document.body.appendChild(div);
      div.appendChild(video);
      video.srcObject = stream;
      await video.play();

      google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true);

      await new Promise((resolve) => capture.onclick = resolve);

      const canvas = document.createElement('canvas');
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      canvas.getContext('2d').drawImage(video, 0, 0);
      stream.getVideoTracks()[0].stop();
      div.remove();
      return canvas.toDataURL('image/jpeg', quality);
    }
    ''')
    display(js)
    data = eval_js('takePhoto({})'.format(quality))
    binary = b64decode(data.split(',')[1])
    with open(filename, 'wb') as f:
        f.write(binary)
    return filename

try:
    print("📷 Ao aparecer o vídeo abaixo, posicione a mão (ou luva) e clique em 'Capturar'!")
    filename = tirar_foto()
    print('Foto capturada! Realizando inferência...')

    # Carregar o modelo que acabou de ser treinado do seu Google Drive
    caminho_modelo = '/content/drive/MyDrive/YOLO_Treinamentos/modelo_maos_luvas/weights/best.pt'
    modelo_treinado = YOLO(caminho_modelo)

    # Fazer a predição na foto capturada
    resultados_teste = modelo_treinado.predict(source=filename, conf=0.5)

    # Extrair e mostrar a imagem com as caixas desenhadas
    res_plotted = resultados_teste[0].plot()
    cv2_imshow(res_plotted)

except Exception as err:
    print("Erro ao tentar usar a webcam. Certifique-se de permitir o acesso do navegador à câmera.")
    print(str(err))
