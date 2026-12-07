# PredictGoal - Documentação do Modelo V1.0.0

## 1. Objetivo

O PredictGoal é um sistema inteligente de análise e previsão
de partidas de futebol que utiliza Machine Learning para
estimar as probabilidades de vitória do mandante, empate
e vitória do visitante.

A primeira versão contempla exclusivamente a Premier League.

## 2. Base de dados

- Campeonato: Premier League.
- Temporadas: 2016/17 até 2025/26.
- Partidas históricas: 3.800.
- Clubes distintos: 34.
- Fonte histórica: OpenFootball.
- Fonte de auditoria: Football-Data.
- Concordância entre as fontes: 100%.
- Divergências de datas: 0.
- Divergências de placares: 0.
- Divergências de resultados: 0.
- Odds utilizadas: nenhuma.

## 3. Engenharia de características

O sistema utiliza 245 características originais:

- Desempenho recente: 84.
- Desempenho como mandante e visitante: 42.
- Confrontos diretos: 69.
- Classificação na temporada: 30.
- Sistema Elo: 8.
- Diferenças estatísticas: 12.

As características são calculadas exclusivamente com
informações anteriores à data da partida analisada.

O pré-processamento utiliza imputação pela mediana
e 114 indicadores de valores ausentes, totalizando
359 características transformadas.

## 4. Metodologia experimental

Foram realizados experimentos de:

- Validação cruzada temporal.
- Otimização de hiperparâmetros.
- Balanceamento de classes.
- Seleção de características.
- Calibração de probabilidades.
- Comparação de modelos.
- Redução dos sinais de overfitting.

A configuração definitiva foi congelada antes da
avaliação no conjunto de teste reservado.

## 5. Divisão definitiva

Treinamento:

- 3.040 partidas.
- Temporadas 2016/17 até 2023/24.
- 80% da base histórica.

Teste final:

- 760 partidas.
- Temporadas 2024/25 e 2025/26.
- 20% da base histórica.

Não existem partidas compartilhadas entre os conjuntos.

O pré-processamento foi ajustado exclusivamente
com os dados de treinamento.

## 6. Configuração definitiva

- Versão: 1.0.0.
- Algoritmo: Random Forest Classifier.
- Cenário: normal.
- Número de árvores: 300.
- Profundidade máxima: 4.
- Min samples split: 10.
- Min samples leaf: 20.
- Max features: 0.3.
- Class weight: None.
- Random state: 42.
- Calibração adicional: nenhuma.

## 7. Resultados do teste final

| Métrica | Resultado |
|---|---:|
| Acurácia | 50,92% |
| Balanced Accuracy | 44,64% |
| Precisão Macro | 33,83% |
| Recall Macro | 44,64% |
| F1 Macro | 38,11% |
| Log Loss | 1,016395 |
| Brier Score | 0,609912 |
| Macro ECE | 0,034823 |
| Previsões corretas | 387 de 760 |

## 8. Comparação com modelos de referência

| Modelo | Acurácia | Log Loss | Brier Score |
|---|---:|---:|---:|
| Dummy Prior | 41,71% | 1,083703 | 0,656529 |
| Regressão Logística | 46,97% | 1,092292 | 0,650809 |
| Random Forest | 50,92% | 1,016395 | 0,609912 |

O Random Forest apresentou o melhor desempenho
em acurácia, Log Loss e Brier Score.

## 9. Desempenho por temporada

| Temporada | Partidas | Acertos | Acurácia |
|---|---:|---:|---:|
| 2024/25 | 380 | 202 | 53,16% |
| 2025/26 | 380 | 185 | 48,68% |
| Total | 760 | 387 | 50,92% |

## 10. Matriz de confusão

| Real / Previsto | Visitante | Empate | Mandante |
|---|---:|---:|---:|
| Visitante | 130 | 0 | 116 |
| Empate | 69 | 0 | 128 |
| Mandante | 60 | 0 | 257 |

## 11. Classes do modelo

- Classe 0: vitória do visitante.
- Classe 1: empate.
- Classe 2: vitória do mandante.

As probabilidades são apresentadas nessa ordem
pelo método predict_proba.

## 12. Limitações

O modelo não classificou corretamente nenhum dos
197 empates do conjunto de teste como resultado
mais provável.

A probabilidade média estimada de empate foi de
22,89%, enquanto a frequência observada foi de
25,92%.

O desempenho varia entre temporadas.

A classificação histórica é reconstruída sem
considerar eventuais punições e deduções de pontos.

O modelo não garante resultados esportivos futuros.

A concordância entre as fontes não substitui a
verificação das permissões de utilização dos dados.

A integração dos dados da temporada atual
permanece pendente.

## 13. Integridade e reprodutibilidade

A configuração definitiva foi congelada antes
da avaliação final.

Foram registrados hashes SHA-256 dos dados,
da configuração e do modelo salvo.

Nenhum hiperparâmetro foi alterado após o teste final.

O modelo encontra-se em:

models/premier_league/random_forest.joblib

O modelo avaliado foi treinado até 2023/24.

Uma futura versão operacional poderá utilizar dados
mais recentes, mas deverá ser identificada
separadamente do modelo utilizado na avaliação.

## 14. Trabalhos futuros

- Implementação da explicabilidade com SHAP.
- Tradução das características para linguagem acessível.
- Integração com o frontend Streamlit.
- Atualização dos dados da temporada atual.
- Avaliação prospectiva de novas partidas.
- Investigação de novas abordagens para empates.

## 15. Conclusão

O PredictGoal V1 demonstrou capacidade de superar
modelos de referência na previsão probabilística
de partidas da Premier League.

Os resultados sustentam sua utilização como
protótipo acadêmico de análise esportiva,
respeitando as limitações identificadas durante
a avaliação experimental.
