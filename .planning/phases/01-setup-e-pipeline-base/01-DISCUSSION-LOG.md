# Phase 1: Setup e Pipeline Base - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-05-23
**Phase:** 1-Setup e Pipeline Base
**Areas discussed:** Pipeline Architecture, Modelo de Segmentação, Estrutura de Diretórios, Formato de Configuração, Walking Skeleton Output

---

## Pipeline Architecture

| Option | Description | Selected |
|--------|-------------|----------|
| Síncrono (simples) | Loop frame-a-frame, mais simples | ✓ |
| Assíncrono com fila | Thread separada + buffer, mais complexo | |
| Exit automático | Salva e encerra ao fim do vídeo | ✓ |
| Loop contínuo | Reinicia o vídeo quando termina | |
| CLI flag pra escolher | Argumento --loop | |
| Janela + salvar frames | cv2.imshow() + salvar frames | |
| Vídeo de saída | cv2.VideoWriter | |
| Ambos | Janela ao vivo + vídeo de saída | ✓ |
| Console com tqdm | Barra de progresso | |
| Logs estruturados | Logs com timestamp + frame + FPS | |
| Ambos | Barra tqdm + logs periódicos | ✓ |
| Sim (pausa) | Tecla Espaço pausa/retoma | ✓ |
| Não | Processamento contínuo | |
| Sim --skip N | Flag CLI para pular frames | ✓ |
| Não | Processar todos os frames | |
| argparse (stdlib) | Já vem com Python | ✓ |
| Click | Decorators, auto-help | |
| Typer | Baseado em Click + type hints | |
| Sim, arquivo de log | Console + arquivo .log | ✓ |
| Só console | Apenas terminal | |
| Pular e continuar | Loga erro, pula frame | |
| Abortar pipeline | Para execução e exibe erro | ✓ |
| Modo configurável | Flag --on-error | |

**User's choice:** Síncrono, exit automático, ambos (janela+vídeo), ambos (tqdm+logs), pausa com Espaço, --skip N, argparse, log em arquivo, abortar em erro.

---

## Modelo de Segmentação

| Option | Description | Selected |
|--------|-------------|----------|
| DeepLabV3+ | SOTA, maior acurácia | |
| UNet | Clássico, mais leve | |
| FPN (Feature Pyramid Network) | Equilíbrio velocidade/acurácia | ✓ |
| Cityscapes | 18 classes, foco urbano | |
| BDD100K | 100k imagens, 19 classes | ✓ |
| ResNet-50 | Equilíbrio, ~25M params | ✓ |
| ResNet-101 | Maior acurácia, ~45M params | |
| EfficientNet-B3 | Eficiente, GPU modesta | |
| ResNeXt-101 | Selecionado para Fase 2 | (Fase 2) |
| Apenas 'car' | Foco no veículo mais comum | ✓ |
| Todas classes veículo | car, truck, bus, motor, bike | |
| 512x512 | Tamanho padrão | ✓ |
| 320x320 | Mais rápido, menos preciso | |
| 640x640 | Mais preciso, mais lento | |
| Carregar uma vez | Modelo reutilizado | ✓ |
| Recarregar por lote | Apenas para memória limitada | |
| GPU (CUDA) | Auto-detect | ✓ |
| Forçar CPU | Sempre CPU | |

**User's choice:** FPN, BDD100K, ResNet-50 (Fase 1, migrar para ResNeXt-101 na Fase 2), apenas classe 'car', 512x512, carregar uma vez, GPU se disponível.

---

## Estrutura de Diretórios

| Option | Description | Selected |
|--------|-------------|----------|
| Organização por camada | src/pipeline/, src/segmentation/, src/tracking/ | ✓ |
| Organização por feature | src/video_processing/, src/vehicle_detection/ | |
| Raiz do projeto | configs/, data/, models/, notebooks/ na raiz | ✓ |
| Tudo dentro de src/ | Mais encapsulado | |
| Pacote Python instalável | pyproject.toml + pip install -e . | ✓ |
| Scripts com sys.path | Mais simples, menos estrutura | |
| notebooks/ na raiz | Pasta dedicada para experimentos | ✓ |
| Sem notebooks | Foco total em .py | |

**User's choice:** Organização por camada, pastas na raiz, pacote Python instalável, notebooks/ na raiz.

---

## Formato de Configuração

| Option | Description | Selected |
|--------|-------------|----------|
| YAML | Legível, comentários, padrão ML/CV | ✓ |
| JSON | Universal, sem comentários | |
| ConfigParser (INI) | Simples, limitado | |
| CLI + YAML | Argparse + YAML, CLI sobrescreve | ✓ |
| Hierarquia completa | CLI > YAML > .env > defaults | |
| Mínimos: video_path, model_path | Apenas essentials | |
| Completos | video, model, output, pipeline sections | ✓ |
| configs/default.yaml | Na pasta configs/ | ✓ |
| config.yaml na raiz | Direto na raiz | |

**User's choice:** YAML, CLI + YAML, config completa, configs/default.yaml.

---

## Walking Skeleton Output

| Option | Description | Selected |
|--------|-------------|----------|
| Frame + máscara + contagem | Segmentar, sobrepor, contar | ✓ |
| Frame + máscara + bounding boxes | Extrair boxes das máscaras | |
| Frame + máscara + salvar frames | Apenas salvar frames | |
| Overlay de texto | 'Vehicles: N' no canto | |
| Contador estilizado | Semi-transparent bg + texto | ✓ |
| Relatório JSON | .json com métricas ao final | ✓ |
| Relatório + console | JSON + print formatado | |
| Só vídeo | Apenas saída visual | |

**User's choice:** Frame + máscara + contagem, contador estilizado, relatório JSON.

---

## the agent's Discretion

- Nomes específicos de arquivos e módulos Python
- Cores e estilo visual do overlay (contador, máscara)
- Estrutura exata do pyproject.toml e dependências
- Formato do relatório JSON (campos específicos além dos listados)

## Deferred Ideas

None.
