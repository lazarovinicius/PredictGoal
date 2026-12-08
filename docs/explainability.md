# PredictGoal — Explicabilidade com SHAP

## 1. Objetivo

O módulo de explicabilidade permite identificar
quais características estatísticas influenciaram
as probabilidades produzidas pelo Random Forest.

As explicações são geradas localmente, em português,
sem utilização de APIs externas ou serviços pagos.

## 2. Modelo utilizado

- Modelo: Random Forest otimizado
- Versão: 1.0.0
- Cenário: normal
- Competição: Premier League
- Árvores: 300
- Profundidade máxima: 4
- Características originais: 245
- Características transformadas: 359
- Indicadores de ausência: 114
- Biblioteca SHAP: 0.54.1

O modelo original permanece inalterado.

## 3. Arquitetura

O sistema possui os seguintes módulos:

- model_loader.py:
  carregamento, cache e integridade do modelo.

- shap_engine.py:
  cálculo das contribuições SHAP.

- feature_mapper.py:
  tradução e classificação das características.

- feature_grouping.py:
  agrupamento das contribuições estatísticas.

- match_explainer.py:
  explicações individuais para cada resultado.

- explanation_generator.py:
  geração de explicações textuais em português.

- prediction_service.py:
  resposta estruturada para integração com o frontend.

## 4. Classes de previsão

| Classe | Resultado |
|---|---|
| away_win | Vitória do visitante |
| draw | Empate |
| home_win | Vitória do mandante |

As três probabilidades são calculadas pelo modelo.

A soma das probabilidades deve ser igual a 1,
respeitando a tolerância numérica estabelecida.

## 5. Categorias estatísticas

| Categoria | Originais | Indicadores | Total |
|---|---:|---:|---:|
| Forma recente | 84 | 40 | 124 |
| Desempenho em casa e fora | 42 | 20 | 62 |
| Confrontos diretos | 69 | 33 | 102 |
| Classificação | 30 | 9 | 39 |
| Sistema Elo | 8 | 0 | 8 |
| Diferenças estatísticas | 12 | 12 | 24 |
| Total | 245 | 114 | 359 |

## 6. Propriedade de aditividade

A probabilidade de cada classe é reconstruída
pela soma do valor base com as contribuições SHAP.

O agrupamento estatístico preserva a soma das
contribuições individuais.

A tolerância utilizada na validação matemática
é de 1e-6.

## 7. Qualidade dos dados

O sistema identifica características disponíveis
e ausentes antes do pré-processamento.

Os valores ausentes são tratados pelo
pré-processador ajustado durante o treinamento.

A completude dos dados não representa uma
medida de confiança ou garantia da previsão.

## 8. Geração textual

As explicações apresentam:

- Resultado com maior probabilidade.
- Fatores favoráveis.
- Fatores desfavoráveis.
- Contribuições das categorias estatísticas.
- Qualidade dos dados.
- Limitações da previsão.

As contribuições são apresentadas em pontos
percentuais, utilizando formatação brasileira.

## 9. Demonstração histórica

Partida: Arsenal x Manchester City
Data: 15/02/2023
Temporada: 2022-23

Probabilidades produzidas:

- Vitória do Arsenal: 33,75%
- Empate: 21,55%
- Vitória do Manchester City: 44,70%

Completude dos dados: 100%.

A categoria Sistema Elo apresentou contribuição
líquida de aproximadamente +15,74 pontos
percentuais para a vitória do visitante.

Esta partida pertence ao conjunto de treinamento
e possui finalidade exclusivamente demonstrativa.

## 10. Testes automatizados

A etapa de explicabilidade possui 48 testes.

Distribuição:

- Carregamento e integridade: 6
- Mapeamento das características: 7
- Motor SHAP: 6
- Agrupamento estatístico: 4
- Explicações individuais: 5
- Geração textual: 7
- Serviço de previsão: 7
- Entradas inválidas: 6

Resultado da suíte completa:

116 testes aprovados e nenhuma falha.

Pequenas diferenças de ponto flutuante entre
execuções independentes são tratadas com
tolerância absoluta de 1e-10 no teste JSON.

## 11. Integridade do modelo

SHA-256 do modelo original:

171be370567c6a0d727ad657efa96d069c7cbabeb99895e93f9df920969d4d69

O módulo de carregamento verifica a integridade
do artefato antes da utilização.

Nenhum retreinamento foi realizado nesta etapa.

## 12. Limitações

As probabilidades são estimativas estatísticas.

As contribuições SHAP explicam o comportamento
do modelo e não demonstram relações causais.

Características correlacionadas podem
compartilhar informações.

O modelo V1.0.0 apresentou dificuldade para
classificar empates como resultado mais provável
na avaliação final.

A completude dos dados não garante a precisão
das previsões.

A integração da temporada atual ainda precisa
ser implementada.

A verificação das permissões de utilização
das fontes de dados permanece pendente.

## 13. Custos

A geração das explicações ocorre localmente.

Não são utilizados:

- APIs pagas de inteligência artificial.
- Serviços pagos de geração textual.
- Assinaturas obrigatórias.

Custo direto de APIs para explicabilidade: R$ 0,00.

## 14. Conclusão

O PredictGoal possui um sistema de explicabilidade
estatística integrado ao Random Forest V1.0.0,
capaz de produzir probabilidades e explicações
estruturadas em português.

A integração definitiva com o frontend e com
as partidas atuais será realizada posteriormente.