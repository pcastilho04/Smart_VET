# 🩺 SMART VET — FASE 4

## Análise de vídeo clínico canino

Este documento cobre o item 1 do Tech Challenge da Fase 4 (análise de vídeo). As partes de áudio (Azure) e de anomalias em sinais vitais e prescrições são documentadas separadamente.

> ⚠️ Ferramenta de triagem. Não estabelece diagnóstico, e todo resultado exige revisão do médico-veterinário. Os limiares são heurísticos e não foram validados clinicamente.

### Requisitos atendidos

| Requisito do enunciado | Implementação |
|---|---|
| Processar vídeos clínicos | `POST /predict/video` e aba **Análise de vídeo**, nos modos fisioterapia e cirurgia |
| Análise postural (OpenPose) | ViTPose-S treinado em AP-10K: 17 pontos do corpo de quadrúpedes |
| Objetos e áreas críticas (YOLOv8) | YOLOv8s: cão, pessoas, tesoura, faca, celular, garrafa e copo |
| Movimentos e eventos fora do padrão | Regras sobre postura, ângulos, marcha, velocidade, presença e objetos |
| Relatório automático | HTML com quadros de evidência, JSON e vídeo anotado |

**Por que não o OpenPose?** Os modelos distribuídos com o OpenPose reconhecem corpo, mãos e face humanos. Os pacientes do Smart VET são cães, e o enunciado aceita "modelos como" o OpenPose. O ViTPose com AP-10K cumpre a mesma função com um esqueleto animal.

### Fluxo

```mermaid
flowchart LR
  V[Vídeo] --> A[Amostragem a 10 quadros/s]
  A --> Y[YOLOv8s<br/>cão, pessoas, objetos]
  Y --> P[ViTPose AP-10K<br/>pose do cão]
  A --> C[Cortes de cena e<br/>movimento da câmera]
  P --> R[Regras]
  Y --> R
  C --> R
  R --> H[Relatório HTML<br/>e vídeo anotado]
  R --> J[Prontuário e e-mail<br/>à equipe médica]
```

Quando há um paciente selecionado, o middleware que já existia em `main.py` grava o resultado no prontuário (ChromaDB) e avisa a equipe por e-mail, se o SMTP estiver configurado. O título começa com `ALERTA DE RISCO ALTO` quando for o caso.

### Eventos detectados

| Evento | Modo | Critério | Risco |
|---|---|---|---|
| Queda ou decúbito | Fisioterapia | Passa de em pé para deitado por ao menos 0,8 s | Alto se em até 1 s; senão, médio |
| Ângulo articular atípico | Fisioterapia | Mais de 25° e z robusto acima de 3,5 em relação ao próprio paciente | Médio |
| Assimetria de marcha | Fisioterapia | Diferença de amplitude esquerda/direita acima de 40%, com ao menos 3 s de marcha | Médio |
| Movimento brusco | Fisioterapia | Acima de 3,5 comprimentos corporais por segundo | Médio |
| Imobilidade prolongada | Fisioterapia | 8 s ou mais | Baixo |
| Paciente fora da área definida | Fisioterapia | 1 s ou mais fora da área informada | Médio |
| Movimento do paciente | Cirurgia | Acima de 0,5 comprimento corporal por segundo | Alto |
| Sem profissional visível | Ambos | 5 s ou mais | Alto em cirurgia; médio em fisioterapia |
| Paciente fora de quadro | Ambos | 2 s ou mais | Médio em cirurgia; baixo em fisioterapia |
| Objeto em área crítica | Ambos | 0,3 s ou mais na área informada ou no entorno do paciente | Médio |

O movimento da câmera é descontado, e nenhuma comparação atravessa um corte de cena. Se o cão, ou a pose na fisioterapia, aparecer em menos de 30% dos quadros, o resultado é **inconclusivo**, e não "sem desvios". Os limiares ficam na classe `Thresholds`, em `video_analysis.py`.

### Como executar

```bash
cd src/back-end/fastapi
pip install -r requirements.txt -r requirements-video.txt
```

O `src/windows.bat` já instala as duas listas. Na primeira análise são baixados o YOLOv8s (22 MB) e o ViTPose (97 MB). Sem `requirements-video.txt`, a API continua funcionando e só `/predict/video` responde 503.

No Docker, use `docker build --build-arg INSTALL_VIDEO=true .`. A opção vem desligada porque o PyTorch aumenta muito a imagem e o consumo de memória no Render.

| Variável | Padrão | Uso |
|---|---|---|
| `MAX_VIDEO_BYTES` | 104857600 | Tamanho máximo do envio |
| `VIDEO_MAX_SECONDS` | 120 | Em vídeos mais longos, só este trecho inicial é analisado, com aviso |
| `VIDEO_TARGET_FPS` | 10 | Quadros analisados por segundo |
| `VIDEO_YOLO_WEIGHTS`, `VIDEO_POSE_WEIGHTS` | vazio | Caminhos de pesos próprios |

```bash
curl -H "X-API-Key: ..." -F file=@sessao.mp4 -F procedure=fisioterapia \
     -F critical_area=20,20,80,90 http://localhost:8000/predict/video
```

`critical_area` é opcional (`x1,y1,x2,y2` em % do quadro). O relatório e o vídeo ficam em `/predict/video/{analysis_id}/report` e `/annotated`. O vídeo original é apagado ao fim da análise; os resultados permanecem em `storage/videos` e podem mostrar pessoas.

### Resultados obtidos

Teste com [vídeo de comportamento canino](https://commons.wikimedia.org/wiki/File:Identification-of-Behaviour-in-Freely-Moving-Dogs-(Canis-familiaris)-Using-Inertial-Sensors-pone.0077814.s009.ogv) (CC BY 3.0), com o comportamento legendado na imagem:

| Trecho | Quadros | Com cão detectado | Postura classificada | Correta |
|---|---:|---:|---:|---:|
| Sentado | 41 | 38 | 30 | 29 |
| Em pé | 49 | 49 | 49 | 49 |
| Passo | 54 | 45 | 39 | 39 |
| Trote | 36 | 28 | 19 | 16 |

A conclusão foi "sem desvios", como esperado para um cão sem alteração aparente. Os limiares foram ajustados neste mesmo vídeo, então esses números não medem a generalização. Com o mesmo limiar de confiança (0,30), trocar o YOLOv8n pelo YOLOv8s elevou a detecção do cão de 44% para 61% em uma amostra de 57 quadros.

No [treinamento veterinário militar](https://commons.wikimedia.org/wiki/File:Veterinary_Readiness_Activity_prepares_medics_for_canine_casualties_(994716).webm) (domínio público), uma montagem com manequim de cão, o vídeo inteiro saiu "inconclusivo". Em um recorte de 6 s, o sistema apontou um possível celular junto ao paciente, mas a imagem mostra torniquetes: é um **falso positivo** do YOLOv8, e por isso o alerta pede confirmação visual.

Queda, assimetria de marcha, ângulo atípico, movimento brusco e movimento em cirurgia foram verificados só com dados sintéticos, em `src/tests/test_video_analysis.py`. Falta testá-los com vídeos reais de cães com alterações.

Em CPU (12 threads), 55 s de vídeo levaram cerca de 2min35s.

### Limitações

- A pose é 2D: câmera oblíqua, pelagem densa ou membro encoberto alteram os ângulos, e a assimetria pode ser efeito da câmera. Prefira visão lateral, câmera fixa e o cão inteiro em quadro.
- O YOLOv8 usa as classes do COCO e não reconhece instrumentos cirúrgicos. Isso exigiria treino com imagens anotadas.
- Com mais de um cão, o sistema acompanha o maior e mais presente.
- O Ultralytics YOLOv8 é distribuído sob AGPL-3.0, o que importa em caso de uso comercial.

### Testes

```bash
cd src/tests
python -m pytest test_video_analysis.py
```
