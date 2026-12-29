# Fork pessoal (Angelo90810)

Fork de [itechmeat/open-second-brain](https://github.com/itechmeat/open-second-brain) ajustado para uso no Hermes do Windows. `upstream` = itechmeat; as mudanças ficam na `main` deste fork, junto com o upstream (merge de 25 commits em 2026-11-17, v1.98.0).

## Mudanças em relação ao upstream

1. **Recall por mensagem traz a regra, não a trilha de evidência.** `brain_context_pack` removia nada do corpo das preferências escritas pelo `dream`, que só contém `## Origin` / `## Recent applications` / `## Recent violations` (listas de wikilinks). Agora essas seções saem e, se nada mais sobrar, o item injeta o `principle` da preferência (`renderBeliefBody` em `src/core/brain/context-pack.ts`). Páginas sem trilha de evidência ficam idênticas.
2. **Recall por mensagem sem duplicar o `active.md`.** O provider do Hermes descarta itens cujo `pref-*` já está em `Brain/active.md` (que a sessão já recebe) e itens `ret-*` (aposentados).
3. **Recall por mensagem configurável** (variáveis no `.env` do perfil Hermes):

   | Variável | Padrão | Efeito |
   |---|---|---|
   | `OPEN_SECOND_BRAIN_PREFETCH` | `true` | `false`/`0`/`off` desliga o recall por mensagem (o lembrete de identidade continua) |
   | `OPEN_SECOND_BRAIN_PREFETCH_MAX_TOKENS` | `1024` | orçamento de tokens do recall por mensagem |
   | `OPEN_SECOND_BRAIN_PREFETCH_SKIP_ACTIVE` | `true` | descarta preferências já presentes em `Brain/active.md` |
   | `OPEN_SECOND_BRAIN_PREFETCH_SKIP_RETIRED` | `true` | descarta crenças aposentadas (`ret-*`) |

4. **Sem WARNING `register_health_check` no Hermes.** O coletor de provedores de memória do Hermes responde a qualquer `register_*` via `__getattr__`; o plugin agora só chama um método de health check que a classe do contexto realmente define.
5. **Embeddings locais de verdade, dentro do processo** (`src/core/search/embeddings/local-transformer-provider.ts`). O provider `local` ganhou um modo transformer, ligado pela chave própria `embedding_local_model` (env `OPEN_SECOND_BRAIN_EMBEDDING_LOCAL_MODEL`). Ele roda um modelo ONNX via `@huggingface/transformers` (dependência opcional) **no próprio processo do o2b**: sem servidor, sem chave, sem cota, sem filtro de conteúdo, e nada fica residente — o modelo carrega no primeiro `embed()` e sai junto com o processo. A única rede é o download único do modelo para `%LOCALAPPDATA%\open-second-brain\models` (ou `$XDG_CACHE_HOME/open-second-brain/models`).
   - Sem `embedding_local_model`, o `local` continua sendo o hashing de antes; `embedding_model` segue ignorado pelo `local` (contrato do upstream), então um modelo remoto esquecido na config nunca troca o embedder.
   - Presets curados mapeiam para os exports ONNX (`intfloat/multilingual-e5-small` → `Xenova/multilingual-e5-small`, 384 dims, janela 512); prefixos `query:`/`passage:` do e5, janela e dimensão vêm do mesmo catálogo do `openai-compat`. Preço tratado como 0 (é local).
   - Config recomendada:

     ```yaml
     search_semantic_enabled: "true"
     embedding_provider: "local"
     embedding_local_model: "intfloat/multilingual-e5-small"
     ```

   | Variável | Padrão | Efeito |
   |---|---|---|
   | `OPEN_SECOND_BRAIN_EMBEDDING_LOCAL_MODEL` | — | liga o transformer local (mesmo que `embedding_local_model`) |
   | `OPEN_SECOND_BRAIN_EMBEDDING_LOCAL_DTYPE` | `q8` | quantização do ONNX (`q8`, `fp16`, `fp32`...) |
   | `OPEN_SECOND_BRAIN_EMBEDDING_LOCAL_CACHE_DIR` | cache da máquina | onde os modelos ficam |
   | `OPEN_SECOND_BRAIN_EMBEDDING_LOCAL_OFFLINE` | — | `1` proíbe download (só usa o cache) |
   | `OPEN_SECOND_BRAIN_EMBEDDING_LOCAL_BATCH` | `8` | trechos por lote (8 mediu mais rápido e ~200 MB mais leve que 32) |
   | `OPEN_SECOND_BRAIN_EMBEDDING_LOCAL_IDLE_MS` | `300000` | descarrega o modelo após esse tempo sem uso (`0` mantém carregado) — o servidor MCP não segura ~450 MB enquanto ninguém busca |

   Medido em 2026-11-29 numa cópia do angelo-vault (722 arquivos, 2.635 trechos, `CHUNK_SIZE=350`): reindex completo em 2min47s sem nenhum erro; consulta ~1,4 s (carga do modelo ~0,6 s); memória ~450 MB com o modelo carregado. Em 12 consultas em português com resposta conhecida, a busca híbrida achou a nota certa no top-3 em 9 (top-1 em 5), contra 7 (top-1 em 4) da busca só por palavra.

   Teste com o modelo real (baixa ~130 MB uma vez): `O2B_TEST_LOCAL_TRANSFORMER=1 bun test tests/core/search/embeddings.local-transformer.test.ts`.

6. **Dream processado pelo modelo que gerou o trabalho** (`src/core/brain/dream-queue/model-routes.ts`, `openai-agent.ts`). Nova chave `dream_agent_routes` (env `OPEN_SECOND_BRAIN_DREAM_AGENT_ROUTES`): lista JSON ordenada de `{ "match": "<glob do modelo>", "harness"?: "claude"|"hermes", "command": <preset | array> }`. Antes da sessão, cada item pronto ganha a sua origem:
   - `board-candidates`: o transcript do assunto (modelo das mensagens do Claude Code) ou a sessão Hermes de mesmo id;
   - os demais: cada evidência tem agente e horário (o horário original do corpo nos registros migrados, senão o HLC); o modelo é o das mensagens do Hermes (`state.db`, só leitura) ou do Claude Code que estavam rodando naquele momento (180 s antes, 10 s depois).
   Um modelo só → a primeira rota que casa responde, com `{model}` preenchido. Origem mista ou desconhecida → `dream_agent_command`. Rota que falha → `dream_agent_command` assume os itens dela. O executor agrupa por rota e a execução grava `items_allowed`, então o `take` de cada sessão só entrega os itens daquele grupo. Sem rotas, nada muda em relação ao upstream.

   `o2b dream agent openai --base-url --model --mcp-config --prompt [--key-env --env-file --session-header]` é um agente mínimo para qualquer API compatível com OpenAI: sobe o servidor MCP da execução, entrega as ferramentas ao modelo e repete até ele parar de chamar ferramentas. A chave vem do ambiente ou só da linha `--key-env` do `--env-file`. No comando, o programa `o2b` é o próprio o2b, sem shell. A resposta é oferecida ao modelo como duas ferramentas, `dream_work_answer_choice` (`value` obrigatório) e `dream_work_answer_text` (`text` obrigatório), porque o GLM nunca preenche campo opcional sem tipo; resposta sem o campo não é enviada (não gasta tentativa); o `model` gravado é sempre o da rota. `O2B_OPENAI_AGENT_TRACE=<arquivo>` grava os turnos e os resultados das ferramentas (nunca a chave). Também foram adicionados `o2b dream agent routes` (lista as rotas e se estão verificadas) e `o2b dream agent check --route N --model ID`, que verifica o modelo da rota; a verificação vale para o comando com `{model}`.

   **Sessão dentro de um harness com MCP de longa duração (Hermes).** O gateway do Hermes mantém os servidores MCP vivos entre sessões e não passa variáveis por sessão. Com `OPEN_SECOND_BRAIN_DREAM_RUN_FILE=<arquivo>`, `o2b mcp --tool-profile dream-executor` sobe sem execução e lê, a cada chamada, a execução atual (run, token, store, device, vault, config) do arquivo que o worker grava em `<estado>/dream/current-run.json` (0600) no início de cada sessão e apaga no fim. O perfil Hermes `o2b-dream` (sem a memória do o2b, `state.db` próprio) tem esse MCP, e as rotas dos modelos do Hermes chamam `hermes -p o2b-dream chat -Q --oneshot --query-file ... -m {model} --provider ...`.

   Configuração desta máquina: Claude → Claude CLI com `--model {model}`; modelos do OpenCode Go (deepseek, glm, minimax, mimo, hy4) → `openai` com o mesmo modelo; o resto (gpt via OAuth do Codex, qwen via Nous, kimi via NVIDIA, origem mista) e o fallback → DeepSeek v4.1 flash.

7. **Orçamento de contexto no bloco do system prompt do Hermes** (2026-12-29). O provider do Hermes puxava `brain_context` inteiro (digest das regras ~18.5k chars) sem passar pelo budgeter que o hook SessionStart usa. Agora `brain_context` aceita `max_chars` e `compact`: `compact` reescreve cada linha de regra confirmada para `- <principle>` (sem id e sem a etiqueta `(scope: ..., confidence: ...)`; 18.5k → 12.5k para as 79 regras — os ids continuam acessíveis pelas ferramentas), e `max_chars` aplica a mesma escada de corte do hook (`budgetActiveBody`, nota apontando o `brain_context` completo). `system_prompt_block()` passa `compact: true` e o orçamento de `OPEN_SECOND_BRAIN_CONTEXT_BUDGET_CHARS` (padrão **13000**, que carrega todas as 79 regras; `off`/`0` devolve o digest inteiro; `OPEN_SECOND_BRAIN_COMPACT_DIGEST=off` desliga só o compact.

8. **Túmulo de regra apagada na view (`o2b-memory/rules.md`) volta a ler** (2026-12-29). O editor de view grava a remoção como `{ status: "retired" }` sem `retired_at`/`retired_by`/`retired_reason`; o `parseRetiredMeta` exige os três e o `brain query --preference` quebrava com `preference missing field: retired_at`. `storeEntryMeta` agora sintetiza os campos faltantes a partir do relógio (HLC) do registro que aposentou (`retired_reason: user-rejected`, `retired_by: [[o2b-memory/rules.md]]`).

9. **Modo ponteiro: uma linha no system prompt obriga a ler as regras** (2026-12-29). Default agora é `OPEN_SECOND_BRAIN_PROMPT_MODE=pointer`: o `system_prompt_block()` devolve uma única linha (~440 chars) mandando o modelo ler `<vault>/o2b-memory/rules-compact.md` inteiro com `read_file` uma vez na sessão (fallback: `brain_context {"compact": true}`), em vez do digest de ~12.5k chars inline. O arquivo compacto (uma regra por linha, sem id/etiqueta, só a seção Confirmed) é gerado por `%LOCALAPPDATA%/hermes/scripts/o2b-rules-compact.py` a partir do digest da store e regenerado diariamente pelo cron `o2b-hygiene` (não há como driftaar). `OPEN_SECOND_BRAIN_PROMPT_MODE=digest` volta ao corpo inline anterior. Hoje (29/12) a linha também manda ler `<vault>/SYSTEM_PROMPT.md` (o prompt operacional universal do vault, antes um documento morto): `_pointer_block()` acrescenta o segundo read_file quando o arquivo existe — a linha passou a 616 chars.

10. **Superfície de ferramentas do modelo enxuta** (2026-12-29). As 12 ferramentas `brain_*` custavam **32.478 chars em TODO request** (quase metade do bloco `tools`: 71.4k → 32.5k de brain). Default agora oculta 6 que o modelo não usa e que os hooks alcançam direto pelo bridge: `brain_search`, `brain_query`, `brain_context_pack`, `brain_context_pack_outcome`, `brain_recall_gate`, `brain_pre_compact_extract` (32.5k → **11.3k**; ficam feedback, apply_evidence, note, pinned_context, context, board). `handle_tool_call` também recusa as ocultas; a linha `[O2B context-pack metadata]` (que mandava chamar o outcome) deixa de ser anexada. `OPEN_SECOND_BRAIN_MODEL_TOOLS_DROP=off` (ou lista separada por vírgula) restaura/escolhe.

11. **Recall por mensagem entrega a regra, não a trilha** (2026-12-29). O `brain_context_pack` injetava o corpo da página da preferência: na era store-only isso é só `## Origin` com listas de wikilinks e `## Retired` com o motivo da rejeição — nada da regra, 4k chars de ruído por mensagem (e a regra vem em `principle`, no frontmatter). `collectCandidates` agora remove as seções-trail (`Origin`, `Recent applications`, `Recent violations`, `Retired`, `Evidence`) e, quando o corpo fica vazio, entrega o `principle`. No provider do Hermes o prefetch também descarta itens de `Brain/retired/` (só carregam trilha + nota de rejeição). `brain_context_pack` do núcleo mantém o comportamento (testes upstream verdes).

12. **Recall por turno: orçamento 400 tokens (era 1024) e botão off** (2026-12-29). Com o modo ponteiro as 79 regras já entram na sessão, então o prefetch vira só rede de segurança: `_PREFETCH_MAX_TOKENS_DEFAULT = 400` e `OPEN_SECOND_BRAIN_PREFETCH_MAX_TOKENS=off` (ou valor) desliga/muda o gate+pack. Também recriado o `%LOCALAPPDATA%/hermes/scripts/o2b-prefetch-smoke.py` (o runbook citava e não existia): mede `system_block_chars`, `tools`/`tools_chars` e `prefetch_chars` com o provider real.

## Atualizar a partir do upstream

Automático: cron `o2b-upstream-sync` (diário às 9h) roda `scripts/o2b-upstream-sync.sh`, que só publica depois de `tsc` e dos testes TS/Python passarem — falhas herdadas do upstream não bloqueiam, falha nova bloqueia e desfaz.

Manual:

```bash
git fetch upstream
git merge upstream/main      # resolver conflitos mantendo as mudanças acima
bun test tests/core/brain/context-pack*
python -m unittest discover -s tests/python -t .
git push origin main
```
