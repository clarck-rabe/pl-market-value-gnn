# Faithful re-implementation of the authors' preprocessing
# (original/player_data_preprocessing.R), reading the raw files produced by
# scripts/collect_data.R instead of scraping.
#
# Usage (from the repo root):
#   Rscript scripts/preprocess_original.R [TM_YEAR_FOR_2024]
#
#   TM_YEAR_FOR_2024 (default 2022): Transfermarkt start_year joined with the 2024
#   FBref stats. 2022 is what the published script does (line 207); 2023 is what
#   the authors' graph actually contains (512 test nodes, see docs/reproduction.md).
#
# Outputs:
#   data/processed/original_tm2024from<Y>/teams_preprocessed.csv
#   data/processed/original_tm2024from<Y>/players_preprocessed_cleaned.csv
#
# The authors' logic is kept ON PURPOSE, including its known defects, so that
# the reproduction can be compared with their published numbers:
#   * FBref season_end_year = Y is joined with Transfermarkt start_year = Y
#     (one season shift, see docs/);
#   * 2024 player stats are joined with the 2022 Transfermarkt values (line 207);
#   * many-to-many join on the player name only.
#
# Unavoidable deviations (documented in docs/reproduction.md):
#   1. player stats come from the pre-compiled FBref files (same columns, already
#      snake-cased: no need for the "MP_Playing.Time" -> "MP_Playing" renames);
#   2. market_value_euro is renamed to Market_Value_Euro (the original script never
#      does it, so its NA filter on line 234 cannot work as written);
#   3. rows with a missing Born are dropped (they would turn the whole feature
#      column into NaN after normalisation in the notebook).

suppressPackageStartupMessages(library(dplyr))

args <- commandArgs(trailingOnly = TRUE)
TM_YEAR_FOR_2024 <- if (length(args) >= 1) as.integer(args[1]) else 2022L

RAW  <- file.path("data", "raw")
OUT  <- file.path("data", "processed", sprintf("original_tm2024from%d", TM_YEAR_FOR_2024))
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)

# ------------------------------------------------------------------ teams
big5_standard <- read.csv(file.path(RAW, "fbref", "fbref_pl_teams_standard.csv"),
                          check.names = FALSE)

pl_standard <- big5_standard %>%
  filter(Season_End_Year %in% 2019:2024) %>%
  filter(Comp == "Premier League" & Team_or_Opponent == "team") %>%
  select(-Comp, -Num_Players, -Team_or_Opponent, -Url) %>%
  rename("Year" = "Season_End_Year", "G_plus_A" = "G+A", "npxG_plus_xAG_Expected" = "npxG+xAG_Expected",
         "Gls_Per_90" = "Gls_Per", "Ast_Per_90" = "Ast_Per",
         "G_plus_A_Per_90" = "G+A_Per", "G_minus_PK_Per_90" = "G_minus_PK_Per",
         "G_plus_A_minus_PK_Per_90" = "G+A_minus_PK_Per", "xG_Per_90" = "xG_Per",
         "xAG_Per_90" = "xAG_Per", "xG_plus_xAG_Per_90" = "xG+xAG_Per",
         "npxG_Per_90" = "npxG_Per", "npxG_plus_xAG_Per_90" = "npxG+xAG_Per")

write.csv(pl_standard, file.path(OUT, "teams_preprocessed.csv"), row.names = FALSE)

# ---------------------------------------------------------------- players
fb_players <- read.csv(file.path(RAW, "fbref", "fbref_pl_players_standard.csv"),
                       check.names = FALSE)

load_values <- function(start_year) {
  read.csv(file.path(RAW, "transfermarkt", sprintf("tm_england_%d.csv", start_year))) %>%
    select(player_name, market_value_euro = player_market_value_euro)
}

load_standard <- function(season_end_year) {
  fb_players %>%
    filter(Season_End_Year == season_end_year) %>%
    select(-Url, -Comp, -Season_End_Year) %>%
    rename(player_name = Player)
}

# year of the FBref stats -> start_year of the Transfermarkt values used by the authors
value_year <- c("2020" = 2020, "2021" = 2021, "2022" = 2022, "2023" = 2023,
                "2024" = TM_YEAR_FOR_2024)  # published script: 2022 (line 207)

players <- bind_rows(lapply(names(value_year), function(y) {
  load_standard(as.integer(y)) %>%
    left_join(load_values(value_year[[y]]), by = "player_name", relationship = "many-to-many") %>%
    mutate(Year = as.integer(y))
}))

players <- players %>%
  rename("Player" = "player_name", "Market_Value_Euro" = "market_value_euro",
         "G_plus_A" = "G+A", "npxG_plus_xAG_Expected" = "npxG+xAG_Expected",
         "Gls_Per_90" = "Gls_Per", "Ast_Per_90" = "Ast_Per",
         "G_plus_A_Per_90" = "G+A_Per", "G_minus_PK_Per_90" = "G_minus_PK_Per",
         "G_plus_A_minus_PK_Per_90" = "G+A_minus_PK_Per", "xG_Per_90" = "xG_Per",
         "xAG_Per_90" = "xAG_Per", "xG_plus_xAG_Per_90" = "xG+xAG_Per",
         "npxG_Per_90" = "npxG_Per", "npxG_plus_xAG_Per_90" = "npxG+xAG_Per")

n_joined <- nrow(players)
players_preprocessed <- players[!is.na(players$Market_Value_Euro), ]
n_value <- nrow(players_preprocessed)
players_preprocessed <- players_preprocessed[!is.na(players_preprocessed$Born), ]

cat("rows after join:", n_joined, "\n")
cat("rows with a market value:", n_value, "\n")
cat("rows dropped for missing Born:", n_value - nrow(players_preprocessed), "\n")
cat("rows per year:\n"); print(table(players_preprocessed$Year))

write.csv(players_preprocessed, file.path(OUT, "players_preprocessed_cleaned.csv"), row.names = FALSE)
