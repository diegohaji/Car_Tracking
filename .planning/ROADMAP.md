# Roadmap — Rastreamento de Veículos com Segmentação

## Project Overview
Segmentar veículos em vídeos de tráfego e rastrear cada um para análise de fluxo. Smart cities / análise de tráfego.

**Stack:** segmentation_models_pytorch, OpenCV, ByteTrack
**Datasets:** BDD100K, Cityscapes
**Deliverables:** Contagem de veículos por minuto, Trajetórias

---

## Phase 1: Setup e Pipeline Base
**Goal:** Setup do projeto, estrutura de diretórios, pipeline de vídeo com OpenCV, inferência básica com segmentation_models_pytorch, Walking Skeleton end-to-end.

**Depends on:** None
**Mode:** mvp

### Requirements
- REQ-01: Setup ambiente Python com dependências (PyTorch, OpenCV, segmentation_models_pytorch, ByteTrack)
- REQ-02: Pipeline de leitura de vídeo (OpenCV) — abrir, ler frames, exibir
- REQ-03: Inferência básica de segmentação em um frame
- REQ-04: Estrutura de diretórios do projeto (src/, data/, configs/, outputs/)
- REQ-05: Script de configuração e entry point unificado

---

## Phase 2: Segmentação Semântica
**Goal:** Implementar segmentação semântica de veículos usando modelo treinado (Cityscapes/BDD100K), pós-processamento de máscaras.

**Depends on:** Phase 1

### Requirements
- REQ-06: Carregar modelo pré-treinado (Cityscapes)
- REQ-07: Segmentar frames em tempo real
- REQ-08: Pós-processamento de máscaras (filtragem, suavização)
- REQ-09: Extrair bounding boxes das máscaras de segmentação

---

## Phase 3: Rastreamento com ByteTrack
**Goal:** Integrar ByteTrack para rastrear veículos através dos frames, associar detecções entre quadros.

**Depends on:** Phase 2

### Requirements
- REQ-10: Integrar ByteTrack com as detecções de segmentação
- REQ-11: Atribuir IDs únicos a cada veículo rastreado
- REQ-12: Manter trajetórias (histórico de posições por ID)
- REQ-13: Tratar re-identificação e oclusão

---

## Phase 4: Análise de Dados e Visualização
**Goal:** Contagem de veículos por minuto, visualização de trajetórias, dashboard de análise de fluxo.

**Depends on:** Phase 3

### Requirements
- REQ-14: Contagem de veículos por minuto / faixa
- REQ-15: Visualização de trajetórias no vídeo
- REQ-16: Métricas de fluxo (velocidade média, densidade)
- REQ-17: Dashboard ou relatório de saída
