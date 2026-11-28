# Download raw data for the project (FBref + Transfermarkt) via worldfootballR.
#
# Usage (from the repo root):
#   Rscript scripts/collect_data.R
#
# Outputs (git-ignored, never modified afterwards):
#   data/raw/fbref/fbref_pl_players_standard.csv   Premier League player standard stats
#   data/raw/fbref/fbref_pl_teams_standard.csv     Premier League team standard stats
#   data/raw/transfermarkt/tm_england_<Y>.csv      Transfermarkt squad values, start_year = Y
#   data/raw/PROVENANCE.txt                        versions and download dates
#
# Differences with the original script (original/player_data_preprocessing.R):
#   * FBref player stats come from load_fb_big5_advanced_season_stats() (pre-compiled
#     FBref files hosted in JaseZiv/worldfootballR_data) because live scraping with
#     fb_league_stats() now returns HTTP 403.
#   * Existing files are reused (local cache) so Transfermarkt is queried only once.
#
# Season conventions (checked, see docs/):
#   FBref season_end_year = 2024        -> season 2023/24
#   Transfermarkt start_year = 2023     -> season 2023/24, value = last valuation of the season

suppressPackageStartupMessages({
  library(worldfootballR)
  library(dplyr)
})

FBREF_SEASONS <- 2019:2025   # season_end_year
TM_SEASONS    <- 2019:2024   # start_year
RAW_DIR       <- file.path("data", "raw")

dir.create(file.path(RAW_DIR, "fbref"), recursive = TRUE, showWarnings = FALSE)
dir.create(file.path(RAW_DIR, "transfermarkt"), recursive = TRUE, showWarnings = FALSE)

log_lines <- c(
  paste("download_date:", format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z")),
  paste("R:", R.version.string),
  paste("worldfootballR:", as.character(packageVersion("worldfootballR")))
)

# ---------------------------------------------------------------- FBref
fbref_file <- function(level) {
  file.path(RAW_DIR, "fbref", sprintf("fbref_pl_%s_standard.csv", level))
}

for (level in c("player", "team")) {
  out <- fbref_file(paste0(level, "s"))
  if (file.exists(out)) {
    message("[cache] ", out)
    next
  }
  message("[fbref] ", level, " stats ", min(FBREF_SEASONS), "-", max(FBREF_SEASONS))
  df <- load_fb_big5_advanced_season_stats(
    season_end_year = FBREF_SEASONS,
    stat_type = "standard",
    team_or_player = level
  ) %>%
    filter(Comp == "Premier League")
  write.csv(df, out, row.names = FALSE)
  log_lines <- c(log_lines, sprintf("%s: %d rows", basename(out), nrow(df)))
}

# --------------------------------------------------------- Transfermarkt
for (y in TM_SEASONS) {
  out <- file.path(RAW_DIR, "transfermarkt", sprintf("tm_england_%d.csv", y))
  if (file.exists(out)) {
    message("[cache] ", out)
    next
  }
  message("[transfermarkt] start_year = ", y)
  df <- tm_player_market_values(country_name = "England", start_year = y)
  write.csv(df, out, row.names = FALSE)
  log_lines <- c(log_lines, sprintf("%s: %d rows", basename(out), nrow(df)))
  Sys.sleep(10)  # be polite between seasons
}

prov <- file.path(RAW_DIR, "PROVENANCE.txt")
cat(log_lines, file = prov, sep = "\n", append = file.exists(prov))
message("done, see ", prov)
