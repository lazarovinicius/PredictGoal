# PredictGoal — Base Operacional

## 1. Objetivo

Integrar os dados históricos da Premier League com os resultados e o calendário da temporada atual, fornecendo uma estrutura para futuras previsões e estatísticas da aplicação.

## 2. Fontes de dados

- OpenFootball: histórico e referência do calendário.
- Open Matchday: resultados atuais, calendário e estatísticas complementares.
- Fixture Download: fornecedor original informado nos registros de resultados do Open Matchday.

Os dados complementares permanecem provisórios enquanto suas permissões de utilização não forem confirmadas.

## 3. Estrutura da base

Auditoria realizada em 08/12/2026:

| Indicador | Quantidade |
|---|---:|
| Temporadas | 11 |
| Partidas históricas | 3800 |
| Partidas da temporada atual | 380 |
| Total de partidas | 4180 |
| Partidas concluídas | 3940 |
| Partidas futuras | 240 |
| Registros estatísticos | 140 |
| Duplicidades | 0 |

## 4. Reconciliação das fontes

- 380 partidas correspondentes.
- 50 placares iguais entre as fontes.
- 90 resultados recuperados.
- Nenhuma divergência de placar.
- Nenhuma divergência de rodada.
- 47 divergências de datas preservadas para auditoria.

O Open Matchday foi adotado como referência provisória para os testes locais da temporada atual.

## 5. Estatísticas complementares

São armazenadas 14 variáveis estatísticas por partida, incluindo finalizações, finalizações no alvo, escanteios, faltas, cartões e placares do primeiro tempo.

A cobertura média observada foi de 92,86%.

Valores ausentes não são substituídos por zero.

## 6. Arquivos gerados

Diretório:

`data/processed/premier_league/provisional/`

Arquivos:

- operational_matches.csv
- operational_statistics.csv
- operational_audit.json

O relatório registra a procedência dos dados, as divergências, os hashes SHA-256 e as restrições de utilização.

## 7. Execução

Na raiz do projeto, com o ambiente virtual ativo:

```bash
python -m backend.preprocessing.build_operational_dataset
```

## 8. Testes automatizados

```bash
python -m pytest tests/test_operational_dataset.py -v
```

Resultado: 20 testes aprovados.

Suíte completa do projeto: 136 testes aprovados.

Os testes operacionais dependem dos arquivos locais necessários e da geração prévia da base operacional.

## 9. Preservação científica

O dataset histórico, o modelo Random Forest V1.0.0 e os resultados da avaliação científica permanecem preservados.

Os dados atuais não foram incorporados ao treinamento do modelo científico.

## 10. Limitações

- Permissões das fontes complementares pendentes.
- Divergências de datas ainda não verificadas independentemente.
- Fuso horário das partidas não confirmado.
- Estatísticas complementares incompletas.
- Ausência de dados de posse de bola.
- Necessidade de atualização periódica.
- Dependência de arquivos locais nos testes de integração.

## 11. Governança

Os arquivos operacionais são provisórios e destinados aos testes locais de desenvolvimento.

Sua publicação não está autorizada nesta fase.

Os arquivos gerados são ignorados pelo Git e não devem ser enviados ao repositório.

## 12. Próximas etapas

- Treinamento do modelo operacional separado.
- Engenharia de características para partidas futuras.
- Serviços de consulta de partidas e estatísticas.
- Serviços de previsão e explicabilidade.
- Integração com o frontend Streamlit.
- Resolução das pendências de utilização das fontes.