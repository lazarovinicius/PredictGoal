# PredictGoal — Modelo Operacional V1.0.0

## Objetivo

Disponibilizar previsões e explicações estatísticas para a aplicação PredictGoal, preservando o modelo científico utilizado na avaliação acadêmica.

## Características técnicas

- Algoritmo: Random Forest.
- Versão: 1.0.0.
- Campeonato: Premier League.
- Temporadas: 2016/17 a 2025/26.
- Partidas de treinamento: 3.800.
- Árvores: 300.
- Profundidade máxima: 4.
- Características originais: 245.
- Características transformadas: 359.
- Indicadores de ausência: 114.
- Acurácia de treinamento: 54,68%.

## Explicabilidade

O modelo utiliza SHAP para explicar as probabilidades de vitória do mandante, empate e vitória do visitante.

As contribuições são organizadas em seis categorias estatísticas, com explicações geradas em português.

## Serviço de previsão

O serviço prediction_service.py permite selecionar explicitamente o modelo científico ou operacional por meio do parâmetro model_type.

O modelo científico permanece como padrão para preservar a compatibilidade.

## Validação

- 20 testes específicos do modelo operacional aprovados.
- 156 testes gerais aprovados.
- Integridade dos dois modelos verificada.
- Aditividade SHAP validada.
- Serialização JSON validada.
- Independência entre os modelos verificada.

## Limitações

O modelo operacional ainda não possui avaliação preditiva independente.

As 760 partidas utilizadas no teste científico foram incorporadas ao treinamento operacional.

A acurácia de treinamento não representa a precisão esperada em partidas futuras.

Nenhum dado provisório da temporada atual foi utilizado no treinamento.

A utilização das fontes complementares depende da verificação das respectivas permissões.

## Preservação

O modelo científico permanece inalterado.

Os arquivos binários dos modelos são armazenados separadamente do repositório Git.

## Custos

Custo financeiro de desenvolvimento até esta etapa: R$ 0,00.