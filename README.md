# Detector de Mãos e Luvas (YOLOv8)

Este repositório contém um pipeline completo para treinar e testar um modelo de detecção de objetos (**YOLOv8**) focado na identificação de **Mãos (Hands)** e **Luvas (Gloves)**. 

O projeto utiliza um subset filtrado do dataset público de EPIs (PPE) do Kaggle, realiza o pré-processamento/filtragem das classes necessárias, treina o modelo utilizando aceleração por GPU no Google Colab e salva os resultados diretamente no Google Drive. Por fim, inclui um script de teste em tempo real utilizando a webcam do computador.

---

## 🚀 Funcionalidades

* **Integração Automática:** Montagem do Google Drive e download direto do dataset via API do Kaggle.
* **Filtragem de Classes:** Extração automatizada apenas das classes de interesse (Mãos e Luvas), remapeando os IDs para o padrão YOLO (0 e 1).
* **Divisão de Dataset:** Separação aleatória automática em 80% para treino (`train`) e 20% para validação (`val`).
* **Treinamento Otimizado:** Uso do YOLOv8 Nano (`yolov8n.pt`) ideal para execuções rápidas e dispositivos leves, configurado para 100 épocas.
* **Interface com Webcam:** Captura de fotos direto pelo navegador (Google Colab) para validação rápida do modelo treinado (`best.pt`).

---

## 🛠️ Pré-requisitos

Para rodar este projeto, você precisará de:
1. Uma conta no **Google Drive** com espaço disponível para salvar os pesos do modelo.
2. Uma conta no **Kaggle** para obter suas credenciais de API.

### Como obter suas credenciais do Kaggle:
1. Acesse o [Kaggle](https://www.kaggle.com/) e faça login.
2. Vá até as configurações da sua conta (*Account*).
3. Role até a seção **API** e clique em **Create New API Token**.
4. Um arquivo chamado `kaggle.json` será baixado. Abra-o para copiar seu `username` e `key`.

---

## 📂 Estrutura do Dataset Gerado

Após a execução do script de filtragem, a estrutura de pastas será organizada da seguinte forma:

```text
dataset_maos_luvas/
├── train/
│   ├── images/  # Imagens de treino
│   └── labels/  # Anotações em TXT (Classe 0 ou 1)
├── val/
│   ├── images/  # Imagens de validação
│   └── labels/  # Anotações em TXT (Classe 0 ou 1)
└── data.yaml    # Arquivo de configuração do YOLOv8
