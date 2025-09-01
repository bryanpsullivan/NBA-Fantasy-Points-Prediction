from nba_api.stats.endpoints import (AllTimeLeadersGrids, AssistLeaders, AssistTracker, BoxScoreAdvancedV2, BoxScoreAdvancedV3, BoxScoreDefensiveV2, BoxScoreFourFactorsV2, BoxScoreFourFactorsV3, 
                                     BoxScoreHustleV2, BoxScoreMatchupsV3, BoxScoreMiscV2, BoxScoreMiscV3, BoxScorePlayerTrackV2, BoxScorePlayerTrackV3, BoxScoreScoringV2,
                                     BoxScoreScoringV3, BoxScoreSummaryV2,  BoxScoreTraditionalV2, BoxScoreTraditionalV3, BoxScoreUsageV2, BoxScoreUsageV3,
                                     CommonAllPlayers, CommonPlayerInfo, CommonPlayoffSeries, CommonTeamRoster,  CommonTeamYears, CumeStatsPlayer, CumeStatsPlayerGames, CumeStatsTeam, 
                                     CumeStatsTeamGames, DefenseHub, DraftBoard, DraftCombineDrillResults, DraftCombineNonStationaryShooting, DraftCombinePlayerAnthro, DraftCombineSpotShooting, 
                                     DraftCombineStats, DraftHistory, FantasyWidget, FranchiseHistory, FranchiseLeaders, FranchisePlayers, GameRotation, GLAlumBoxScoreSimilarityScore, 
                                     HomePageLeaders, HomePageV2, HustleStatsBoxScore, InfographicFanDuelPlayer, ISTStandings, MatchupsRollup, LeadersTiles, LeagueDashLineups, LeagueDashOppPtShot, 
                                     LeagueDashPlayerBioStats, LeagueDashPlayerClutch, LeagueDashPlayerPtShot, LeagueDashPlayerShotLocations, LeagueDashPlayerStats, LeagueDashPtDefend, LeagueDashPtStats,
                                     LeagueDashPtTeamDefend, LeagueDashTeamClutch, LeagueDashTeamPtShot, LeagueDashTeamShotLocations, LeagueDashTeamStats, LeagueGameFinder, LeagueGameLog, 
                                     LeagueHustleStatsPlayer, LeagueHustleStatsTeam, LeagueLeaders, LeagueLineupViz, LeaguePlayerOnDetails, LeagueSeasonMatchups, LeagueStandings, LeagueStandingsV3, 
                                     PlayByPlay, PlayByPlayV2, PlayByPlayV3, PlayerAwards, PlayerCareerByCollege, PlayerCareerByCollegeRollup, PlayerCareerStats, PlayerCompare, PlayerDashboardByClutch, 
                                     PlayerDashboardByGameSplits, PlayerDashboardByGeneralSplits, PlayerDashboardByLastNGames, PlayerDashboardByShootingSplits, PlayerDashboardByTeamPerformance, PlayerDashboardByYearOverYear,
                                     PlayerDashPtPass, PlayerDashPtReb, PlayerDashPtShotDefend,  PlayerDashPtShots, PlayerEstimatedMetrics, PlayerFantasyProfile, PlayerFantasyProfileBarGraph, PlayerGameLog, PlayerGameLogs, 
                                     PlayerGameStreakFinder, PlayerIndex, PlayerNextNGames, PlayerProfileV2, PlayerVsPlayer, PlayoffPicture, ScoreboardV2, ShotChartDetail, ShotChartLeagueWide, 
                                     ShotChartLineupDetail, SynergyPlayTypes, TeamAndPlayersVsPlayers, TeamDashboardByGeneralSplits, TeamDashboardByShootingSplits, TeamDashLineups, TeamDashPtPass,
                                     TeamDashPtReb, TeamDashPtShots, TeamDetails, TeamEstimatedMetrics, TeamGameLog, TeamGameLogs, TeamGameStreakFinder, TeamHistoricalLeaders, TeamInfoCommon, TeamPlayerDashboard, 
                                     TeamPlayerOnOffDetails, TeamPlayerOnOffSummary, TeamVsPlayer, TeamYearByYearStats, VideoDetails, VideoDetailsAsset, VideoEvents, VideoStatus, WinProbabilityPBP)
                                    #BoxScoreSimilarityScore, Scoreboard,
from nba_ml.data.data_preprocessing import (drop_columns, standardize_game_id_columns, standardize_player_id_columns, inject_standard_team_id_column, 
                                inject_standard_game_id_column, standardize_min_column, inject_standard_player_id_column, dynamic_merge_general, standardize_multiple_player_ids, standardize_team_id_columns, 
                                inject_standard_season_column, standardize_column_mappings, add_opponent_team_id, extract_play_description_features, add_team_matchup_opponent_stats, enrich_with_coach_info_for_team,
                                normalize_vs_player_name_format, merge_playervsplayer_generic_matchups, enrich_boxscore_team_stats_with_summary, enrich_boxscore_player_stats_with_summary, infer_game_type_from_id,
                                infer_season_from_game_id, enrich_with_coach_info_for_team2)
from typing import Union, List
from concurrent.futures import ThreadPoolExecutor, as_completed
from inspect import signature
import os
import pandas as pd
import numpy as np
import random
import time
import re 
import socket
import json
import logging
 



# Initialize a logger for logging information and errors throughout the data processing workflow
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)  # Set logging level to DEBUG for detailed log messages
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
logger.addHandler(handler)




ENDPOINTS_MAP = {
    'alltimeleaders_gp': (AllTimeLeadersGrids, 0, ['timeout']),
    'alltimeleaders_pts': (AllTimeLeadersGrids, 1, ['timeout']),
    'alltimeleaders_ast': (AllTimeLeadersGrids, 2, ['timeout']),
    'alltimeleaders_stl': (AllTimeLeadersGrids, 3, ['timeout']),
    'alltimeleaders_oreb': (AllTimeLeadersGrids, 4, ['timeout']),
    'alltimeleaders_dreb': (AllTimeLeadersGrids, 5, ['timeout']),
    'alltimeleaders_reb': (AllTimeLeadersGrids, 6, ['timeout']),
    'alltimeleaders_blk': (AllTimeLeadersGrids, 7, ['timeout']),
    'alltimeleaders_fgm': (AllTimeLeadersGrids, 8, ['timeout']),
    'alltimeleaders_fga': (AllTimeLeadersGrids, 9, ['timeout']),
    'alltimeleaders_fg_pct': (AllTimeLeadersGrids, 10, ['timeout']),
    'alltimeleaders_tov': (AllTimeLeadersGrids, 11, ['timeout']),
    'alltimeleaders_fg3m': (AllTimeLeadersGrids, 12, ['timeout']),
    'alltimeleaders_fg3a': (AllTimeLeadersGrids, 13, ['timeout']),
    'alltimeleaders_fg3_pct': (AllTimeLeadersGrids, 14, ['timeout']),
    'alltimeleaders_pf': (AllTimeLeadersGrids, 15, ['timeout']),
    'alltimeleaders_ftm': (AllTimeLeadersGrids, 16, ['timeout']),
    'alltimeleaders_fta': (AllTimeLeadersGrids, 17, ['timeout']),
    'alltimeleaders_ft_pct': (AllTimeLeadersGrids, 18, ['timeout']),
    
    'assistleaders': (AssistLeaders, 0, ['timeout']),
    'assisttracker': (AssistTracker, 0, ['timeout']),

    'boxscoreadvancedv2_playerstats': (BoxScoreAdvancedV2, 0, ['game_id', 'timeout']),
    'boxscoreadvancedv2_teamstats': (BoxScoreAdvancedV2, 1, ['game_id', 'timeout']),
    'boxscoreadvancedv3_playerstats': (BoxScoreAdvancedV3, 0, ['game_id', 'timeout']),
    'boxscoreadvancedv3_teamstats': (BoxScoreAdvancedV3, 1, ['game_id', 'timeout']),
    
    'boxscoredefensivestatsv2_playerstats': (BoxScoreDefensiveV2, 0, ['game_id', 'timeout']),
    'boxscoredefensivestatsv2_teamstats': (BoxScoreDefensiveV2, 1, ['game_id', 'timeout']),

    'boxscorefourfactorsv2_playerstats': (BoxScoreFourFactorsV2, 0, ['game_id', 'timeout']),
    'boxscorefourfactorsv2_teamstats': (BoxScoreFourFactorsV2, 1, ['game_id', 'timeout']),
    'boxscorefourfactorsv3_playerstats': (BoxScoreFourFactorsV3, 0, ['game_id', 'timeout']),
    'boxscorefourfactorsv3_teamstats': (BoxScoreFourFactorsV3, 1, ['game_id', 'timeout']),

    'boxscorehustlev2_playerstats': (BoxScoreHustleV2, 0, ['game_id', 'timeout']),
    'boxscorehustlev2_teamstats': (BoxScoreHustleV2, 1, ['game_id', 'timeout']),

    'boxscorematchupsv3_playerstats': (BoxScoreMatchupsV3, 0, ['game_id', 'timeout']),

    'boxscoremiscv2_playerstats': (BoxScoreMiscV2, 0, ['game_id', 'timeout']),
    'boxscoremiscv2_teamstats': (BoxScoreMiscV2, 1, ['game_id', 'timeout']),
    'boxscoremiscv3_playerstats': (BoxScoreMiscV3, 0, ['game_id', 'timeout']),
    'boxscoremiscv3_teamstats': (BoxScoreMiscV3, 1, ['game_id', 'timeout']),

    'boxscoreplayertrackv2_playerstats': (BoxScorePlayerTrackV2, 0, ['game_id', 'timeout']),
    'boxscoreplayertrackv2_teamstats': (BoxScorePlayerTrackV2, 1, ['game_id', 'timeout']),
    'boxscoreplayertrackv3_playerstats': (BoxScorePlayerTrackV3, 0, ['game_id', 'timeout']),
    'boxscoreplayertrackv3_teamstats': (BoxScorePlayerTrackV3, 1, ['game_id', 'timeout']),

    'boxscorescoringv2_playerstats': (BoxScoreScoringV2, 0, ['game_id', 'timeout']),
    'boxscorescoringv2_teamstats': (BoxScoreScoringV2, 1, ['game_id', 'timeout']),
    'boxscorescoringv3_playerstats': (BoxScoreScoringV3, 0, ['game_id', 'timeout']),
    'boxscorescoringv3_teamstats': (BoxScoreScoringV3, 1, ['game_id', 'timeout']),

    #'boxscoresimilarityscores': (BoxScoreSimilarityScore, 0, ['person1_id', 'person2_id', 'timeout']),

    'boxscoresummaryv2_gamesummary': (BoxScoreSummaryV2, 0, ['game_id', 'timeout']),
    'boxscoresummaryv2_otherstats': (BoxScoreSummaryV2, 1, ['game_id', 'timeout']),
    'boxscoresummaryv2_officials': (BoxScoreSummaryV2, 2, ['game_id', 'timeout']),
    'boxscoresummaryv2_inactiveplayers': (BoxScoreSummaryV2, 3, ['game_id', 'timeout']),
    'boxscoresummaryv2_gameinfo': (BoxScoreSummaryV2, 4, ['game_id', 'timeout']),
    'boxscoresummaryv2_linescore': (BoxScoreSummaryV2, 5, ['game_id', 'timeout']),
    'boxscoresummaryv2_lastmeeting': (BoxScoreSummaryV2, 6, ['game_id', 'timeout']),
    'boxscoresummaryv2_seasonseries': (BoxScoreSummaryV2, 7, ['game_id', 'timeout']),
    'boxscoresummaryv2_availablevideo': (BoxScoreSummaryV2, 8, ['game_id', 'timeout']),

    'boxscoretraditionalv2_playerstats': (BoxScoreTraditionalV2, 0, ['game_id', 'timeout']),
    'boxscoretraditionalv2_teamstats': (BoxScoreTraditionalV2, 1, ['game_id', 'timeout']),
    'boxscoretraditionalv2_teamstarterbenchstats': (BoxScoreTraditionalV2, 2, ['game_id', 'timeout']),
    'boxscoretraditionalv3_playerstats': (BoxScoreTraditionalV3, 0, ['game_id', 'timeout']),
    'boxscoretraditionalv3_teamstats': (BoxScoreTraditionalV3, 1, ['game_id', 'timeout']),
    'boxscoretraditionalv3_teamstarterbenchstats': (BoxScoreTraditionalV3, 2, ['game_id', 'timeout']),

    'boxscoretraditionalv2_playerstats_fp': (BoxScoreTraditionalV2, 0, ['game_id', 'season', 'timeout']),

    'boxscoreusagev2_playerstats': (BoxScoreUsageV2, 0, ['game_id', 'timeout']),
    'boxscoreusagev2_teamstats': (BoxScoreUsageV2, 1, ['game_id', 'timeout']),
    'boxscoreusagev3_playerstats': (BoxScoreUsageV3, 0, ['game_id', 'timeout']),
    'boxscoreusagev3_teamstats': (BoxScoreUsageV3, 1, ['game_id', 'timeout']),

    'boxscorev2_playerstats_combined': (BoxScoreUsageV2, 0, ['game_id', 'timeout']),

    'commonallplayers_commonallplayers': (CommonAllPlayers, 0, ['timeout']),

    'commonplayerinfo_commonplayerinfo': (CommonPlayerInfo, 0, ['player_id', 'timeout']),
    'commonplayerinfo_playerheadlinestats': (CommonPlayerInfo, 1, ['player_id', 'timeout']),
    'commonplayerinfo_availableseasons': (CommonPlayerInfo, 2, ['player_id', 'timeout']),

    'commonplayoffseries_commonplayoffseries': (CommonPlayoffSeries, 0, ['timeout']),

    'commonteamroster_commonteamroster': (CommonTeamRoster, 0, ['team_id', 'season', 'timeout']),
    'commonteamroster_coaches': (CommonTeamRoster, 1, ['team_id', 'season', 'timeout']),

    'commonteamyears_teamyears': (CommonTeamYears, 0, ['timeout']),

    'cumestatsplayer_gamebygamestats': (CumeStatsPlayer, 0, ['player_id', 'game_ids', 'season', 'timeout']),
    'cumestatsplayer_totalplayerstats': (CumeStatsPlayer, 1, ['player_id', 'game_ids', 'season', 'timeout']),

    'cumestatsplayergames_cumestatsplayergames': (CumeStatsPlayerGames, 0, ['player_id', 'timeout']),

    'cumestatsteam_gamebygamestats': (CumeStatsTeam, 0, ['team_id', 'season', 'timeout']),
    'cumestatsteam_totalteamstats': (CumeStatsTeam, 1, ['team_id', 'season', 'timeout']),

    'cumestatsteamgames_cumestatsteamgames': (CumeStatsTeamGames, 0, ['team_id', 'season', 'timeout']),

    'defensehub_defensehubstat1': (DefenseHub, 0, ['season', 'timeout']),
    'defensehub_defensehubstat2': (DefenseHub, 1, ['season', 'timeout']),
    'defensehub_defensehubstat3': (DefenseHub, 2, ['season', 'timeout']),
    'defensehub_defensehubstat4': (DefenseHub, 3, ['season', 'timeout']),
    'defensehub_defensehubstat5': (DefenseHub, 4, ['season', 'timeout']),
    'defensehub_defensehubstat6': (DefenseHub, 5, ['season', 'timeout']),
    'defensehub_defensehubstat7': (DefenseHub, 6, ['season', 'timeout']),
    'defensehub_defensehubstat8': (DefenseHub, 7, ['season', 'timeout']),
    'defensehub_defensehubstat9': (DefenseHub, 8, ['season', 'timeout']),
    
    'draftboard_draftboard': (DraftBoard, 0, ['timeout']),
    
    'draftcombinedrillresults_results': (DraftCombineDrillResults, 0, ['timeout']),
    'draftcombinenonstationary_results': (DraftCombineNonStationaryShooting, 0, ['timeout']),
    'draftcombineplayeranthro_results': (DraftCombinePlayerAnthro, 0, ['timeout']),
    'draftcombinespotshooting_results': (DraftCombineSpotShooting, 0, ['timeout']),
    'draftcombinestats_draftcombinestats': (DraftCombineStats, 0, ['timeout']),
    
    'drafthistory_drafthistory': (DraftHistory, 0, ['timeout']),

    'fantasywidget_fantasywidgetresult': (FantasyWidget, 0, ['season', 'timeout']),
    
    'franchisehistory_franchisehistory': (FranchiseHistory, 0, ['timeout']),
    'franchisehistory_defunctteams': (FranchiseHistory, 1, ['timeout']),
    
    'franchiseleaders_franchiseleaders': (FranchiseLeaders, 0, ['team_id', 'timeout']),
    
    'franchiseplayers_franchiseplayers': (FranchisePlayers, 0, ['team_id', 'timeout']),

    'gamerotation_awayteam': (GameRotation, 0, ['game_id', 'timeout']),
    'gamerotation_hometeam': (GameRotation, 1, ['game_id', 'timeout']),
    
    'glalumboxscoresimilarityscore_glalumboxscoresimilarityscore': (GLAlumBoxScoreSimilarityScore, 0, ['person1_id', 'person2_id', 'timeout']),

    'homepageleaders_homepageleaders': (HomePageLeaders, 0, ['timeout']),
    'homepageleaders_leagueaverage': (HomePageLeaders, 1, ['timeout']),
    'homepageleaders_leaguemax': (HomePageLeaders, 2, ['timeout']),
    
    'homepagev2_homepagestat1': (HomePageV2, 0, ['timeout']),
    'homepagev2_homepagestat2': (HomePageV2, 1, ['timeout']),
    'homepagev2_homepagestat3': (HomePageV2, 2, ['timeout']),
    'homepagev2_homepagestat4': (HomePageV2, 3, ['timeout']),
    'homepagev2_homepagestat5': (HomePageV2, 4, ['timeout']),
    'homepagev2_homepagestat6': (HomePageV2, 5, ['timeout']),
    'homepagev2_homepagestat7': (HomePageV2, 6, ['timeout']),
    'homepagev2_homepagestat8': (HomePageV2, 7, ['timeout']),
    
    'hustlestatsboxscore_hustlestatsavailable': (HustleStatsBoxScore, 0, ['game_id', 'timeout']),
    'hustlestatsboxscore_playerstats': (HustleStatsBoxScore, 1, ['game_id', 'timeout']),
    'hustlestatsboxscore_teamstats': (HustleStatsBoxScore, 2, ['game_id', 'timeout']),

    'infographicfanduelplayer_fanduelplayer': (InfographicFanDuelPlayer, 0, ['game_id', 'timeout']),
    
    'iststandings_standings': (ISTStandings, 0, ['league_id', 'season', 'section', 'timeout']),
    
    'matchupsrollup_matchupsrollup': (MatchupsRollup, 0, ['season', 'timeout']),

    'matchupsrollup_position_pts_per_min': (MatchupsRollup, 0, ['season', 'timeout']),
    'matchupsrollup_position_fg_pct': (MatchupsRollup, 0, ['season', 'timeout']),
    'matchupsrollup_total_pts_per_min': (MatchupsRollup, 0, ['season', 'timeout']),
    'matchupsrollup_total_fg_pct': (MatchupsRollup, 0, ['season', 'timeout']),

    'leaderstiles_leaderstiles': (LeadersTiles, 0, ['timeout']),
    'leaderstiles_alltimeseasonhigh': (LeadersTiles, 1, ['timeout']),
    'leaderstiles_lastseasonhigh': (LeadersTiles, 2, ['timeout']),
    'leaderstiles_lowseasonhigh': (LeadersTiles, 3, ['timeout']),
    
    'leaguedashlineups_lineups': (LeagueDashLineups, 0, ['season', 'group_quantity', 'timeout']),
    'leaguedashlineups_lineups_2': (LeagueDashLineups, 0, ['season', 'group_quantity', 'timeout']),
    
    'leaguedashoppptshot_oppptshots': (LeagueDashOppPtShot, 0, ['season', 'timeout']),
    
    'leaguedashplayerbiostats_biostats': (LeagueDashPlayerBioStats, 0, ['season', 'timeout']),
    'leaguedashplayerclutch_clutchstats': (LeagueDashPlayerClutch, 0, ['season', 'timeout']),
    'leaguedashplayerptshot_ptshots': (LeagueDashPlayerPtShot, 0, ['season', 'timeout']),
    'leaguedashplayershotlocations_shotlocations': (LeagueDashPlayerShotLocations, 0, ['season', 'timeout']),
    'leaguedashplayerstats_playerstats': (LeagueDashPlayerStats, 0, ['season', 'timeout']),
    
    'leaguedashptdefend_ptdefend': (LeagueDashPtDefend, 0, ['season', 'timeout']),
    'leaguedashptstats_ptstats': (LeagueDashPtStats, 0, ['season', 'timeout']),
    'leaguedashptteamdefend_ptteamdefend': (LeagueDashPtTeamDefend, 0, ['season', 'timeout']),
    
    'leaguedashteamclutch_teamclutch': (LeagueDashTeamClutch, 0, ['season', 'timeout']),
    'leaguedashteamptshot_teamptshots': (LeagueDashTeamPtShot, 0, ['season', 'timeout']),
    'leaguedashteamshotlocations_shotlocations': (LeagueDashTeamShotLocations, 0, ['season', 'timeout']),
    'leaguedashteamstats_teamstats': (LeagueDashTeamStats, 0, ['season', 'timeout']),
    
    'leaguegamefinder_gamefinderresults': (LeagueGameFinder, 0, ['timeout']),
    
    'leaguegamelog_gamelog': (LeagueGameLog, 0, ['season', 'timeout']),
    
    'leaguehustlestatsplayer_hustlestatsplayer': (LeagueHustleStatsPlayer, 0, ['season', 'timeout']),
    'leaguehustlestatsteam_hustlestatsteam': (LeagueHustleStatsTeam, 0, ['season', 'timeout']),
    
    'leagueleaders_leagueleaders': (LeagueLeaders, 0, ['season', 'timeout']),
    
    'leaguelineupviz_leaguelineupviz': (LeagueLineupViz, 0, ['season', 'minutes_min', 'timeout']),
    
    'leagueplayerondetails_playersoncourt': (LeaguePlayerOnDetails, 0, ['season', 'team_id', 'timeout']),

    'leagueseasonmatchups_seasonmatchups': (LeagueSeasonMatchups, 0, ['season', 'timeout']),

    'leagueseasonmatchups_seasonmatchups_offense': (LeagueSeasonMatchups, 0, ['season', 'timeout']),
    'leagueseasonmatchups_seasonmatchups_defense': (LeagueSeasonMatchups, 0, ['season', 'timeout']),
    
    'leaguestandings_standings': (LeagueStandings, 0, ['season', 'timeout']),
    'leaguestandingsv3_standings': (LeagueStandingsV3, 0, ['season', 'timeout']),

    'playbyplay_playbyplay': (PlayByPlay, 0, ['game_id', 'timeout']),
    'playbyplay_availablevideo': (PlayByPlay, 1, ['game_id', 'timeout']),
    'playbyplayv2_playbyplay': (PlayByPlayV2, 0, ['game_id', 'timeout']),
    'playbyplayv2_availablevideo': (PlayByPlayV2, 1, ['game_id', 'timeout']),
    'playbyplayv3_playbyplay': (PlayByPlayV3, 0, ['game_id', 'timeout']),
    'playbyplayv3_availablevideo': (PlayByPlayV3, 1, ['game_id', 'timeout']),

    'playbyplayv2_playbyplay_teams': (PlayByPlayV2, 0, ['game_id', 'timeout']),
    'playbyplayv3_playbyplay_teams': (PlayByPlayV3, 0, ['game_id', 'timeout']),
    
    'playerawards_playerawards': (PlayerAwards, 0, ['player_id', 'timeout']),
    
    'playercareerbycollege_careerbycollege': (PlayerCareerByCollege, 0, ['college', 'timeout']),
    
    'playercareerbycollegerollup_east': (PlayerCareerByCollegeRollup, 0, ['timeout']),
    'playercareerbycollegerollup_south': (PlayerCareerByCollegeRollup, 1, ['timeout']),
    'playercareerbycollegerollup_midwest': (PlayerCareerByCollegeRollup, 2, ['timeout']),
    'playercareerbycollegerollup_west': (PlayerCareerByCollegeRollup, 3, ['timeout']),
    
    'playercareerstats_seasontotalregularseason': (PlayerCareerStats, 0, ['player_id', 'timeout']),
    'playercareerstats_careertotalregularseason': (PlayerCareerStats, 1, ['player_id', 'timeout']),
    'playercareerstats_seasontotalpostseason': (PlayerCareerStats, 2, ['player_id', 'timeout']),
    'playercareerstats_careertotalpostseason': (PlayerCareerStats, 3, ['player_id', 'timeout']),
    'playercareerstats_seasonallstargame': (PlayerCareerStats, 4, ['player_id', 'timeout']), #
    'playercareerstats_careerallstargame': (PlayerCareerStats, 5, ['player_id', 'timeout']), #

    'playercareerstats_careertotalregularseason_per_game': (PlayerCareerStats, 1, ['player_id', 'timeout']),
    'playercareerstats_careertotalregularseason_per_min': (PlayerCareerStats, 1, ['player_id', 'timeout']),
    'playercareerstats_careertotalpostseason_per_game': (PlayerCareerStats, 3, ['player_id', 'timeout']),
    'playercareerstats_careertotalpostseason_per_min': (PlayerCareerStats, 3, ['player_id', 'timeout']),
    'playercareerstats_seasontotalregularseason_per_game': (PlayerCareerStats, 0, ['player_id', 'timeout']),
    'playercareerstats_seasontotalregularseason_per_min': (PlayerCareerStats, 0, ['player_id', 'timeout']),
    'playercareerstats_seasontotalpostseason_per_game': (PlayerCareerStats, 2, ['player_id', 'timeout']),
    'playercareerstats_seasontotalpostseason_per_min': (PlayerCareerStats, 2, ['player_id', 'timeout']),

    'playercompare_overallcompare': (PlayerCompare, 0, ['player_id_list', 'vs_player_id_list', 'timeout']),
    'playercompare_overallcompare_fantasy_points': (PlayerCompare, 0, ['player_id_list', 'vs_player_id_list', 'timeout']),
    'playercompare_overallcompare_fg_pct': (PlayerCompare, 0, ['player_id_list', 'vs_player_id_list', 'timeout']),
    'playercompare_individual': (PlayerCompare, 1, ['player_id_list', 'vs_player_id_list', 'timeout']),
    
    'playerdashboardbyclutch_overall': (PlayerDashboardByClutch, 0, ['player_id', 'timeout']),
    'playerdashboardbyclutch_last5min5point': (PlayerDashboardByClutch, 1, ['player_id', 'timeout']),
    'playerdashboardbyclutch_last3min5point': (PlayerDashboardByClutch, 2, ['player_id', 'timeout']),
    'playerdashboardbyclutch_last1min5point': (PlayerDashboardByClutch, 3, ['player_id', 'timeout']),
    'playerdashboardbyclutch_last30sec3point': (PlayerDashboardByClutch, 4, ['player_id', 'season','timeout']),
    'playerdashboardbyclutch_last10sec3point': (PlayerDashboardByClutch, 5, ['player_id', 'timeout']),
    'playerdashboardbyclutch_last5minplusminus5point': (PlayerDashboardByClutch, 6, ['player_id', 'timeout']),
    'playerdashboardbyclutch_last3minplusminus5point': (PlayerDashboardByClutch, 7, ['player_id', 'timeout']),
    'playerdashboardbyclutch_last1minplusminus5point': (PlayerDashboardByClutch, 8, ['player_id', 'timeout']),
    'playerdashboardbyclutch_last30sec3point2': (PlayerDashboardByClutch, 9, ['player_id', 'timeout']),
    'playerdashboardbyclutch_last10sec3point2': (PlayerDashboardByClutch, 10, ['player_id', 'timeout']),

    'playerdashboardbyclutch_overall_per_game': (PlayerDashboardByClutch, 0, ['player_id', 'timeout']),
    'playerdashboardbyclutch_overall_per_min': (PlayerDashboardByClutch, 0, ['player_id', 'timeout']),

    'playerdashboardbygamesplits_overall': (PlayerDashboardByGameSplits, 0, ['player_id', 'timeout']),
    'playerdashboardbygamesplits_byhalf': (PlayerDashboardByGameSplits, 1, ['player_id', 'timeout']),
    'playerdashboardbygamesplits_byperiod': (PlayerDashboardByGameSplits, 2, ['player_id', 'timeout']),
    'playerdashboardbygamesplits_byscoremargin': (PlayerDashboardByGameSplits, 3, ['player_id', 'timeout']),
    'playerdashboardbygamesplits_byactualmargin': (PlayerDashboardByGameSplits, 4, ['player_id', 'season', 'timeout']),
    
    'playerdashboardbygeneralsplits_overall': (PlayerDashboardByGeneralSplits, 0, ['player_id', 'season', 'timeout']),
    'playerdashboardbygeneralsplits_location': (PlayerDashboardByGeneralSplits, 1, ['player_id', 'timeout']),
    'playerdashboardbygeneralsplits_winslosses': (PlayerDashboardByGeneralSplits, 2, ['player_id', 'timeout']),
    'playerdashboardbygeneralsplits_month': (PlayerDashboardByGeneralSplits, 3, ['player_id', 'season', 'timeout']),
    'playerdashboardbygeneralsplits_prepostallstar': (PlayerDashboardByGeneralSplits, 4, ['player_id', 'timeout']),
    'playerdashboardbygeneralsplits_startingposition': (PlayerDashboardByGeneralSplits, 5, ['player_id', 'timeout']),
    'playerdashboardbygeneralsplits_daysrest': (PlayerDashboardByGeneralSplits, 6, ['player_id', 'timeout']),
    
    'playerdashboardbylastngames_overall': (PlayerDashboardByLastNGames, 0, ['player_id', 'timeout']),
    'playerdashboardbylastngames_last5': (PlayerDashboardByLastNGames, 1, ['player_id', 'timeout']),
    'playerdashboardbylastngames_last10': (PlayerDashboardByLastNGames, 2, ['player_id', 'timeout']),
    'playerdashboardbylastngames_last15': (PlayerDashboardByLastNGames, 3, ['player_id', 'timeout']),
    'playerdashboardbylastngames_last20': (PlayerDashboardByLastNGames, 4, ['player_id', 'timeout']),
    'playerdashboardbylastngames_gamenumber': (PlayerDashboardByLastNGames, 5, ['player_id', 'timeout']),
    
    'playerdashboardbyshootingsplits_overall': (PlayerDashboardByShootingSplits, 0, ['season', 'player_id', 'timeout']),
    'playerdashboardbyshootingsplits_shot5ft': (PlayerDashboardByShootingSplits, 1, ['player_id', 'timeout']),
    'playerdashboardbyshootingsplits_shot8ft': (PlayerDashboardByShootingSplits, 2, ['player_id', 'timeout']),
    'playerdashboardbyshootingsplits_shotarea': (PlayerDashboardByShootingSplits, 3, ['player_id', 'timeout']),
    'playerdashboardbyshootingsplits_assistedshot': (PlayerDashboardByShootingSplits, 4, ['season', 'player_id', 'timeout']),
    'playerdashboardbyshootingsplits_shottypesummary': (PlayerDashboardByShootingSplits, 5, ['player_id', 'timeout']),
    'playerdashboardbyshootingsplits_shottype': (PlayerDashboardByShootingSplits, 6, ['player_id', 'timeout']),
    'playerdashboardbyshootingsplits_assistedby': (PlayerDashboardByShootingSplits, 7, ['season', 'player_id', 'timeout']),

    'playerdashboardbyteamperformance_overall': (PlayerDashboardByTeamPerformance, 0, ['player_id', 'season', 'timeout']),
    'playerdashboardbyteamperformance_pointsscored': (PlayerDashboardByTeamPerformance, 1, ['player_id', 'season', 'timeout']),
    'playerdashboardbyteamperformance_scoredifferential': (PlayerDashboardByTeamPerformance, 2, ['player_id', 'season', 'timeout']),
    'playerdashboardbyteamperformance_pointsagainst': (PlayerDashboardByTeamPerformance, 3, ['player_id', 'season', 'timeout']),

    'playerdashboardbyyear_overall': (PlayerDashboardByYearOverYear, 0, ['player_id', 'timeout']),
    'playerdashboardbyyear_byyear': (PlayerDashboardByYearOverYear, 1, ['player_id', 'season', 'timeout']),
    
    'playerdashptpass_passesmade': (PlayerDashPtPass, 0, ['player_id', 'team_id', 'season', 'timeout']),
    'playerdashptpass_passesreceived': (PlayerDashPtPass, 1, ['player_id', 'team_id', 'season', 'timeout']),
    
    'playerdashptreb_numcontested': (PlayerDashPtReb, 2, ['player_id', 'team_id', 'season', 'timeout']),
    'playerdashptreb_overall': (PlayerDashPtReb, 0, ['player_id', 'team_id', 'season', 'timeout']),
    'playerdashptreb_rebdistance': (PlayerDashPtReb, 4, ['player_id', 'team_id', 'season', 'timeout']),
    'playerdashptreb_shotdistance': (PlayerDashPtReb, 3, ['player_id', 'team_id', 'season', 'timeout']),
    'playerdashptreb_shottype': (PlayerDashPtReb, 1, ['player_id', 'team_id', 'season', 'timeout']),
    
    'playerdashptshotdefend_defendingshots': (PlayerDashPtShotDefend, 0, ['player_id', 'team_id', 'season', 'timeout']),
    
    'playerdashptshots_overall': (PlayerDashPtShots, 0, ['player_id', 'team_id', 'season', 'timeout']),
    'playerdashptshots_assistedshot': (PlayerDashPtShots, 1, ['player_id', 'team_id', 'season', 'timeout']),
    'playerdashptshots_shotclockrange': (PlayerDashPtShots, 2, ['player_id', 'team_id', 'season', 'timeout']),
    'playerdashptshots_dribblerange': (PlayerDashPtShots, 3, ['player_id', 'team_id', 'season', 'timeout']),
    'playerdashptshots_closedefdistrange': (PlayerDashPtShots, 4, ['player_id', 'team_id', 'season', 'timeout']),
    'playerdashptshots_touchtimerange': (PlayerDashPtShots, 6, ['player_id', 'team_id', 'season', 'timeout']),
    
    'playerestimatedmetrics_estimatedmetrics': (PlayerEstimatedMetrics, 0, ['season', 'timeout']),
    
    'playerfantasyprofile_overall': (PlayerFantasyProfile, 0, ['player_id', 'timeout']),
    'playerfantasyprofile_location': (PlayerFantasyProfile, 1, ['player_id', 'timeout']),
    'playerfantasyprofile_lastngames': (PlayerFantasyProfile, 2, ['player_id', 'timeout']),
    'playerfantasyprofile_daysrestmodified': (PlayerFantasyProfile, 3, ['player_id', 'timeout']),
    'playerfantasyprofile_opponent': (PlayerFantasyProfile, 4, ['player_id', 'timeout']),
    
    'playerfantasyprofilebargraph_seasonavg': (PlayerFantasyProfileBarGraph, 0, ['player_id', 'timeout']),
    'playerfantasyprofilebargraph_lastfivegamesavg': (PlayerFantasyProfileBarGraph, 1, ['player_id', 'timeout']),
    
    'playergamelog_gamelog': (PlayerGameLog, 0, ['player_id', 'season', 'timeout']),
    
    'playergamelogs_gamelogs': (PlayerGameLogs, 0, ['season_nullable', 'timeout']),
    
    # Not using this dataset.
    'playergamestreakfinder_gamestreakfinderresults': (PlayerGameStreakFinder, 0, ['timeout']), 
    
    'playerindex_playerindex': (PlayerIndex, 0, ['season', 'timeout']),
    
    'playernextngames_nextngames': (PlayerNextNGames, 0, ['player_id', 'timeout']),
    
    ###### Same as playercareerstats
    'playerprofilev2_seasontotalsregularseason': (PlayerProfileV2, 0, ['player_id', 'timeout']), ######
    'playerprofilev2_careertotalsregularseason': (PlayerProfileV2, 1, ['player_id', 'timeout']), ######
    'playerprofilev2_seasontotalspostseason': (PlayerProfileV2, 2, ['player_id', 'timeout']), ######
    'playerprofilev2_careertotalspostseason': (PlayerProfileV2, 3, ['player_id', 'timeout']), ######
    'playerprofilev2_seasontotalsallstarseason': (PlayerProfileV2, 4, ['player_id', 'timeout']), #
    'playerprofilev2_careertotalallstarseason': (PlayerProfileV2, 5, ['player_id', 'timeout']), #
    'playerprofilev2_seasontotalspreseason': (PlayerProfileV2, 8, ['player_id', 'timeout']),
    'playerprofilev2_careertotalspreseason': (PlayerProfileV2, 9, ['player_id', 'timeout']),
    'playerprofilev2_seasonrankingsregularseason': (PlayerProfileV2, 10, ['player_id', 'timeout']),
    'playerprofilev2_seasonrankingspostseason': (PlayerProfileV2, 11, ['player_id', 'timeout']),
    'playerprofilev2_seasonhighs': (PlayerProfileV2, 12, ['player_id', 'timeout']), #
    'playerprofilev2_careerhighs': (PlayerProfileV2, 13, ['player_id', 'timeout']), #
    
    'playervsplayer_overall': (PlayerVsPlayer, 0, ['player_id', 'vs_player_id', 'season', 'timeout']),
    'playervsplayer_onoffcourt': (PlayerVsPlayer, 1, ['player_id', 'vs_player_id', 'season', 'timeout']),
    'playervsplayer_shotdistanceoverall': (PlayerVsPlayer, 2, ['player_id', 'vs_player_id', 'season', 'timeout']),
    'playervsplayer_shotdistanceoncourt': (PlayerVsPlayer, 3, ['player_id', 'vs_player_id', 'season', 'timeout']),
    'playervsplayer_shotdistanceoffcourt': (PlayerVsPlayer, 4, ['player_id', 'vs_player_id', 'season', 'timeout']),
    'playervsplayer_shotareaoverall': (PlayerVsPlayer, 5, ['player_id', 'vs_player_id', 'season', 'timeout']),
    'playervsplayer_shotareaoncourt': (PlayerVsPlayer, 6, ['player_id', 'vs_player_id', 'season', 'timeout']),
    'playervsplayer_shotareaoffcourt': (PlayerVsPlayer, 7, ['player_id', 'vs_player_id', 'season', 'timeout']),
    'playervsplayer_playerinfo': (PlayerVsPlayer, 8, ['player_id', 'vs_player_id', 'season', 'timeout']),
    'playervsplayer_vsplayerinfo': (PlayerVsPlayer, 9, ['player_id', 'vs_player_id', 'season', 'timeout']),
    
    'playoffpicture_eastconf': (PlayoffPicture, 0, ['league_id', 'season_id', 'timeout']),
    'playoffpicture_westconf': (PlayoffPicture, 1, ['league_id', 'season_id', 'timeout']),
    'playoffpicture_eastconfstandings': (PlayoffPicture, 2, ['league_id', 'season_id', 'timeout']),
    'playoffpicture_westconfstandings': (PlayoffPicture, 3, ['league_id', 'season_id', 'timeout']),
    'playoffpicture_eastconfremaininggames': (PlayoffPicture, 4, ['league_id', 'season_id', 'timeout']),
    'playoffpicture_westconfremaininggames': (PlayoffPicture, 5, ['league_id', 'season_id', 'timeout']),

    # All scoreboard datasets don't seem to work.
    #'scoreboard_available': (Scoreboard, 0, ['game_date', 'timeout']),
    #'scoreboard_eastconfstandingsbyday': (Scoreboard, 1, ['game_date', 'timeout']),
    #'scoreboard_gameheader': (Scoreboard, 2, ['game_date', 'timeout']),
    #'scoreboard_lastmeeting': (Scoreboard, 3, ['game_date', 'timeout']),
    #'scoreboard_linescore': (Scoreboard, 4, ['game_date', 'timeout']),
    #'scoreboard_seriesstandings': (Scoreboard, 5, ['game_date', 'timeout']),
    #'scoreboard_westconfstandingsbyday': (Scoreboard, 6, ['game_date', 'timeout']),
    
    'scoreboardv2_available': (ScoreboardV2, 0, ['game_date', 'timeout']),
    'scoreboardv2_eastconfstandingsbyday': (ScoreboardV2, 1, ['game_date', 'timeout']),
    'scoreboardv2_gameheader': (ScoreboardV2, 2, ['game_date', 'timeout']),
    'scoreboardv2_lastmeeting': (ScoreboardV2, 3, ['game_date', 'timeout']),
    'scoreboardv2_linescore': (ScoreboardV2, 4, ['game_date', 'timeout']),
    'scoreboardv2_seriesstandings': (ScoreboardV2, 5, ['game_date', 'timeout']),
    'scoreboardv2_teamleaders': (ScoreboardV2, 6, ['game_date', 'timeout']),
    'scoreboardv2_ticketlinks': (ScoreboardV2, 7, ['game_date', 'timeout']),
    'scoreboardv2_westconfstandingsbyday': (ScoreboardV2, 8, ['game_date', 'timeout']),
    
    'shotchartdetail_shotchartdetail': (ShotChartDetail, 0, ['player_id', 'team_id', 'season_nullable', 'timeout']),
    'shotchartdetail_leagueaverages': (ShotChartDetail, 1, ['player_id', 'team_id', 'season_nullable', 'timeout']),
    
    'shotchartleaguewide_leaguewide': (ShotChartLeagueWide, 0, ['season', 'timeout']),
    
    'shotchartlineupdetail_shotchartlineupdetail': (ShotChartLineupDetail, 0, ['season', 'timeout']),
    'shotchartlineupdetail_shotchartlineupleagueaverage': (ShotChartLineupDetail, 1, ['season', 'timeout']),
    
    'synergyplaytypes_synergyplaytype': (SynergyPlayTypes, 0, ['season', 'timeout']),

    # Skipping but can come back to use and probably should
    'teamandplayersvsplayers_playersvsplayers': (TeamAndPlayersVsPlayers, 0, ['season', 'team_id', 'vs_team_id', 'player_id1', 'player_id2', 'player_id3', 'player_id4', 'player_id5', 'vs_player_id1', 'vs_player_id2', 'vs_player_id3', 'vs_player_id4', 'vs_player_id5', 'timeout']),
    'teamandplayersvsplayers_teamplayersvsplayersoff': (TeamAndPlayersVsPlayers, 1, ['season', 'team_id', 'vs_team_id', 'player_id1', 'player_id2', 'player_id3', 'player_id4', 'player_id5', 'vs_player_id1', 'vs_player_id2', 'vs_player_id3', 'vs_player_id4', 'vs_player_id5', 'timeout']),
    'teamandplayersvsplayers_teamplayersvsplayerson': (TeamAndPlayersVsPlayers, 2, ['season', 'team_id', 'vs_team_id', 'player_id1', 'player_id2', 'player_id3', 'player_id4', 'player_id5', 'vs_player_id1', 'vs_player_id2', 'vs_player_id3', 'vs_player_id4', 'vs_player_id5', 'timeout']),
    'teamandplayersvsplayers_teamvsplayers': (TeamAndPlayersVsPlayers, 3, ['season', 'team_id', 'vs_team_id', 'player_id1', 'player_id2', 'player_id3', 'player_id4', 'player_id5', 'vs_player_id1', 'vs_player_id2', 'vs_player_id3', 'vs_player_id4', 'vs_player_id5', 'timeout']),
    'teamandplayersvsplayers_teamvsplayersoff': (TeamAndPlayersVsPlayers, 4, ['season', 'team_id', 'vs_team_id', 'player_id1', 'player_id2', 'player_id3', 'player_id4', 'player_id5', 'vs_player_id1', 'vs_player_id2', 'vs_player_id3', 'vs_player_id4', 'vs_player_id5', 'timeout']),
    
    'teamdashboardbygeneralsplits_overall': (TeamDashboardByGeneralSplits, 0, ['season', 'team_id', 'timeout']),
    'teamdashboardbygeneralsplits_location': (TeamDashboardByGeneralSplits, 1, ['season', 'team_id', 'timeout']),
    'teamdashboardbygeneralsplits_winslosses': (TeamDashboardByGeneralSplits, 2, ['season', 'team_id', 'timeout']),
    'teamdashboardbygeneralsplits_month': (TeamDashboardByGeneralSplits, 3, ['season', 'team_id', 'timeout']),
    'teamdashboardbygeneralsplits_prepostallstar': (TeamDashboardByGeneralSplits, 4, ['season', 'team_id', 'timeout']),
    'teamdashboardbygeneralsplits_daysrest': (TeamDashboardByGeneralSplits, 5, ['season', 'team_id', 'timeout']),
    
    'teamdashboardbyshootingsplits_overall': (TeamDashboardByShootingSplits, 0, ['season', 'team_id', 'timeout']),
    'teamdashboardbyshootingsplits_shot5ft': (TeamDashboardByShootingSplits, 1, ['season', 'team_id', 'timeout']),
    'teamdashboardbyshootingsplits_shot8ft': (TeamDashboardByShootingSplits, 2, ['season', 'team_id', 'timeout']),
    'teamdashboardbyshootingsplits_shotarea': (TeamDashboardByShootingSplits, 3, ['season', 'team_id', 'timeout']),
    'teamdashboardbyshootingsplits_assistedshot': (TeamDashboardByShootingSplits, 4, ['season', 'team_id', 'timeout']),
    'teamdashboardbyshootingsplits_shottype': (TeamDashboardByShootingSplits, 5, ['season', 'team_id', 'timeout']),
    'teamdashboardbyshootingsplits_assistedby': (TeamDashboardByShootingSplits, 6, ['season', 'team_id', 'timeout']),
    
    'teamdashlineups_overall': (TeamDashLineups, 0, ['team_id', 'season', 'timeout']),
    'teamdashlineups_lineups': (TeamDashLineups, 1, ['team_id', 'season', 'timeout']),
    
    'teamdashlineups_lineups_2': (TeamDashLineups, 1, ['team_id', 'season', 'timeout']),

    'teamdashptpass_passesreceived': (TeamDashPtPass, 0, ['team_id', 'season', 'timeout']),
    'teamdashptpass_passesmade': (TeamDashPtPass, 1, ['team_id', 'season', 'timeout']),
    
    'teamdashptreb_overallrebounding': (TeamDashPtReb, 0, ['team_id', 'season', 'timeout']),
    'teamdashptreb_shottyperebounding': (TeamDashPtReb, 1, ['team_id', 'season', 'timeout']),
    'teamdashptreb_numcontestedrebounding': (TeamDashPtReb, 2, ['team_id', 'season', 'timeout']),
    'teamdashptreb_shotdistancerebounding': (TeamDashPtReb, 3, ['team_id', 'season', 'timeout']),
    'teamdashptreb_rebdistancerebounding': (TeamDashPtReb, 4, ['team_id', 'season', 'timeout']),
    
    'teamdashptshots_generalshooting': (TeamDashPtShots, 0, ['team_id', 'season', 'timeout']),
    'teamdashptshots_shotclockshooting': (TeamDashPtShots, 1, ['team_id', 'season', 'timeout']),
    'teamdashptshots_dribbleshooting': (TeamDashPtShots, 2, ['team_id', 'season', 'timeout']),
    'teamdashptshots_closestdefendersshootingtotal': (TeamDashPtShots, 3, ['team_id', 'season', 'timeout']),
    'teamdashptshots_closestdefendershooting': (TeamDashPtShots, 4, ['team_id', 'season', 'timeout']),
    'teamdashptshots_touchtimeshooting': (TeamDashPtShots, 5, ['team_id', 'season', 'timeout']),
    
    'teamdetails_teambackground': (TeamDetails, 0, ['team_id', 'timeout']),
    'teamdetails_teamhistory': (TeamDetails, 1, ['team_id', 'timeout']),
    'teamdetails_teamsocialsites': (TeamDetails, 2, ['team_id', 'timeout']),
    'teamdetails_teamawardschampionships': (TeamDetails, 3, ['team_id', 'timeout']),
    'teamdetails_teamawardsconf': (TeamDetails, 4, ['team_id', 'timeout']),
    'teamdetails_teamawardsdiv': (TeamDetails, 5, ['team_id', 'timeout']),
    'teamdetails_teamhof': (TeamDetails, 6, ['team_id', 'timeout']),
    'teamdetails_teamretired': (TeamDetails, 7, ['team_id', 'timeout']),
    
    'teamestimatedmetrics_teamestimatedmetrics': (TeamEstimatedMetrics, 0, ['timeout']),
    
    'teamgamelog_teamgamelog': (TeamGameLog, 0, ['season', 'team_id', 'timeout']),
    
    'teamgamelog_teamgamelog_regular': (TeamGameLog, 0, ['team_id', 'season', 'season_type_nullable', 'timeout']),
    'teamgamelog_teamgamelog_postseason': (TeamGameLog, 0, ['team_id', 'season', 'season_type_nullable', 'timeout']),

    'teamgamelogs_gamelogs': (TeamGameLogs, 0, ['season_nullable', 'timeout']),
    
    'teamgamestreakfinder_teamgamestreakfinderresults': (TeamGameStreakFinder, 0, ['timeout']),
    
    'teamhistoricalleaders_careerleadersbyteam': (TeamHistoricalLeaders, 0, ['team_id', 'timeout']),
    
    'teaminfocommon_teaminfocommon': (TeamInfoCommon, 0, ['team_id', 'timeout']),
    'teaminfocommon_teamseasonranks': (TeamInfoCommon, 1, ['team_id', 'timeout']),
    'teaminfocommon_availableseasons': (TeamInfoCommon, 2, ['team_id', 'timeout']),
    
    'teamplayerdashboard_teamoverall': (TeamPlayerDashboard, 0, ['team_id', 'season', 'timeout']),
    'teamplayerdashboard_playersseasontotals': (TeamPlayerDashboard, 1, ['team_id', 'season', 'timeout']),
    
    'teamplayeronoffdetails_overall': (TeamPlayerOnOffDetails, 0, ['team_id', 'season', 'timeout']),
    'teamplayeronoffdetails_playersoncourt': (TeamPlayerOnOffDetails, 1, ['team_id', 'season', 'timeout']),
    'teamplayeronoffdetails_playersoffcourt': (TeamPlayerOnOffDetails, 2, ['team_id', 'season', 'timeout']),
    
    'teamplayeronoffsummary_overall': (TeamPlayerOnOffSummary, 0, ['team_id', 'season', 'timeout']),
    'teamplayeronoffsummary_playersoncourt': (TeamPlayerOnOffSummary, 1, ['team_id', 'season', 'timeout']),
    'teamplayeronoffsummary_playersoffcourt': (TeamPlayerOnOffSummary, 2, ['team_id', 'season', 'timeout']),
    
    'teamvsplayer_overall': (TeamVsPlayer, 0, ['team_id', 'season', 'timeout']),
    'teamvsplayer_vsplayeroverall': (TeamVsPlayer, 1, ['team_id', 'season', 'timeout']),
    'teamvsplayer_onoffcourt': (TeamVsPlayer, 2, ['team_id', 'season', 'timeout']),
    'teamvsplayer_shotdistanceoverall': (TeamVsPlayer, 3, ['team_id', 'season', 'timeout']),
    'teamvsplayer_shotareaoverall': (TeamVsPlayer, 4, ['team_id', 'season', 'timeout']),
    'teamvsplayer_shotareaoffcourt': (TeamVsPlayer, 5, ['team_id', 'season', 'timeout']),
    'teamvsplayer_shotareaoncourt': (TeamVsPlayer, 6, ['team_id', 'season', 'timeout']),
    'teamvsplayer_shotdistanceoffcourt': (TeamVsPlayer, 7, ['team_id', 'season', 'timeout']),
    'teamvsplayer_shotdistanceoncourt': (TeamVsPlayer, 8, ['team_id', 'season', 'timeout']),
    
    'teamyearbyyearstats_teamstats': (TeamYearByYearStats, 0, ['team_id', 'timeout']),

    'videodetails_videodetails_0': (VideoDetails, 0, ['team_id', 'player_id', 'timeout']),
    'videodetails_videodetails_1': (VideoDetails, 1, ['team_id', 'player_id', 'timeout']),
    
    'videodetailsasset_videodetailsasset_0': (VideoDetailsAsset, 0, ['team_id', 'player_id', 'timeout']),
    'videodetailsasset_videodetailsasset_1': (VideoDetailsAsset, 1, ['team_id', 'player_id', 'timeout']),
    
    'videoevents_videoevents_0': (VideoEvents, 0, ['game_id', 'timeout']),
    'videoevents_videoevents_1': (VideoEvents, 1, ['game_id', 'timeout']),
    
    'videostatus_videostatus_0': (VideoStatus, 0, ['timeout']),
    'videostatus_videostatus_1': (VideoStatus, 1, ['timeout']),
    
    'winprobabilitypbp_winprobpbp': (WinProbabilityPBP, 0, ['game_id', 'timeout']),
    'winprobabilitypbp_gameinfo': (WinProbabilityPBP, 1, ['game_id', 'timeout']),
}




# FOUNDATIONAL CODE


def fetch_data_by_key(key, dynamic_params):
    """
    Fetches the dataset using the correct function and filters out only the required parameters 
    for the dataset.

    Args:
        key (str): The key for the dataset in the ENDPOINTS_MAP.
        dynamic_params (dict): Dictionary containing all available dynamic parameters.

    Returns:
        pd.DataFrame: The fetched data.
    """
    if not isinstance(dynamic_params, dict):
        logger.error(f"dynamic_params should be a dictionary, but got {type(dynamic_params)}")
        return None

    if key not in ENDPOINTS_MAP:
        logger.error(f"Key {key} not found in ENDPOINTS_MAP.")
        return None

    # Extract the dataset function, index, and required parameters
    endpoint_func, dataset_index, required_params = ENDPOINTS_MAP[key]
    
    # Filter only the required parameters for this specific dataset
    filtered_params = {param: dynamic_params[param] for param in required_params if param in dynamic_params}

    try:
        logger.debug(f"Fetching data for {key} with dynamic params: {filtered_params}")
        data_instance = endpoint_func(**filtered_params)
        
        if not hasattr(data_instance, 'get_data_frames'):
            logger.error(f"Error fetching dataset {dataset_index} from {endpoint_func.__name__}: Method get_data_frames not found.")
            return None

        data_frames = data_instance.get_data_frames()
        if data_frames and dataset_index < len(data_frames):
            df = data_frames[dataset_index]
            logger.info(f"Successfully fetched dataset {key}.")
            return df
        else:
            logger.error(f"Dataset index {dataset_index} is out of range or no data found.")
            return None

    except Exception as e:
        logger.error(f"Error fetching data for key {key}: {str(e)}")
        return None
    

def is_connected(host="8.8.8.8", port=53, timeout=3):
    """Check for internet connection."""
    try:
        socket.setdefaulttimeout(timeout)
        socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect((host, port))
        return True
    except socket.error:
        return False


def wait_for_internet(check_interval=60):
    """Block until internet connection is restored."""
    logger.warning("🛑 Waiting for internet connection to resume...")
    while not is_connected():
        time.sleep(check_interval)
    logger.info("🌐 Internet reconnected. Resuming fetch...")


def fetch_dataset(endpoint_class, dataset_index, max_retries=7, base_delay=60, **params):
    """
    Fetch a dataset from an NBA API endpoint with smart retry and internet resume support.

    Args:
        endpoint_class: NBA API class to call.
        dataset_index (int): Index of the dataset to extract.
        max_retries (int): Number of retry attempts.
        base_delay (int): Base delay (in seconds) for exponential backoff.
        **params: Additional parameters passed to the endpoint.

    Returns:
        pd.DataFrame: The requested dataset or an empty DataFrame if failed.
    """
    attempt = 0
    while attempt < max_retries:
        if not is_connected():
            wait_for_internet()
            continue

        try:
            attempt += 1
            logger.debug(f"🚀 Attempt {attempt}: Fetching {endpoint_class.__name__} with params: {params}")

            endpoint = endpoint_class(**params)
            data_frames = endpoint.get_data_frames()

            if not data_frames or dataset_index >= len(data_frames):
                logger.warning(f"⚠️ Dataset index {dataset_index} out of bounds. Only {len(data_frames)} available.")
                return pd.DataFrame()

            df = data_frames[dataset_index]
            if df is None or not isinstance(df, pd.DataFrame) or df.empty:
                logger.warning(f"⚠️ No usable data returned for index {dataset_index} from {endpoint_class.__name__}")
                return pd.DataFrame()

            logger.debug(f"✅ Successfully fetched dataset index {dataset_index} from {endpoint_class.__name__}")

            # Add this delay to throttle fetch speed
            time.sleep(random.uniform(0.1, 0.5))

            return df

        except Exception as e:
            err_msg = str(e)

            if "'NoneType' object has no attribute 'values'" in err_msg or "list index out of range" in err_msg:
                logger.warning(f"⚠️ API returned no data for {endpoint_class.__name__} — skipping retries.")
                return pd.DataFrame()

            logger.error(f"❌ Error fetching from {endpoint_class.__name__} (index {dataset_index}): {err_msg}")

            if attempt < max_retries:
                wait = base_delay * (2 ** (attempt - 1)) + random.uniform(0, 3)
                logger.warning(f"⏳ Retrying in {int(wait)} seconds...")
                time.sleep(wait)
            else:
                logger.error(f"❌ Final retry failed for {endpoint_class.__name__} with params: {params}")
                try:
                    with open("failed_fetches.log", "a") as f:
                        f.write(json.dumps({
                            "endpoint": endpoint_class.__name__,
                            "params": params,
                            "dataset_index": dataset_index
                        }) + "\n")
                except Exception as log_err:
                    logger.warning(f"⚠️ Could not write to failed_fetches.log: {log_err}")
                return pd.DataFrame()

    return pd.DataFrame()




# GENERAL MODEL FETCH CODE


def fetch_general_dataset_fpwl(
    dataset_key,
    column_mapping,
    season=None,
    other_params=None,
    dataset_parameter_map=None,
    dataset_config=None,
    preprocess_params=None,
    is_target_dataset=False,
    inject_descriptor=None
):
    """
    Generalized function to fetch and combine a dataset with explicit season filtering and dynamic parameter handling.

    Args:
        dataset_key (str): The key identifying the dataset.
        column_mapping (dict): Mapping for standardizing column names.
        season (str): The season to fetch data for (e.g., '2023-24').
        other_params (dict): Additional parameters for fetching data.
        dataset_parameter_map (dict): Default parameters for each dataset key.

    Returns:
        pd.DataFrame: Combined and processed DataFrame containing the dataset.
    """
    logger.info(f"Fetching dataset: {dataset_key}")

    other_params = other_params or {}

    # Handle dataset defaults
    if dataset_parameter_map is None:
        dataset_parameter_map = {}
    if dataset_config is None:
        dataset_config = {}

    from nba_ml.core.general_model import DATASET_CONFIGS_2

    # Load dataset config and column mappings
    dataset_config = DATASET_CONFIGS_2.get(dataset_key, {})
    column_mapping = dataset_config.get("column_mappings", {})
    requires_injection = dataset_config.get("requires_injection", False)

    # Start with default fetch_params from config
    import copy
    fetch_params = copy.deepcopy(dataset_config.get("fetch_params", {}))

    # Expand inject_descriptor into real fetch_params using column mappings
    if inject_descriptor and isinstance(inject_descriptor, dict):
        for std_key, value in inject_descriptor.items():
            mapped_keys = column_mapping.get(std_key, [])
            if not isinstance(mapped_keys, list):
                mapped_keys = [mapped_keys]
            for real_key in mapped_keys:
                fetch_params[real_key] = value[:] if isinstance(value, list) else value

    # Always apply other_params mapping, even if inject_descriptor is not used
    if isinstance(other_params, dict):
        for std_key, mapped_keys in column_mapping.items():
            if std_key in other_params:
                if not isinstance(mapped_keys, list):
                    mapped_keys = [mapped_keys]
                for real_key in mapped_keys:
                    fetch_params[real_key] = other_params[std_key]

    # Clean up mismatched parameters for special cases
    if dataset_key == "infographicfanduelplayer_fanduelplayer":
        # Rename 'game_ids' → 'game_id'
        if "game_ids" in other_params:
            other_params["game_id"] = other_params.pop("game_ids")

        # Drop 'player_id' if present (not needed for this dataset)
        if "player_id" in other_params:
            del other_params["player_id"]

        logger.debug(f"🔧 Cleaned fetch params for infographic: {other_params}")

    # Normalize all known parameter values in other_params
    for key in list(other_params.keys()):
        val = other_params[key]
        if val is not None and not isinstance(val, list):
            other_params[key] = [val]

    # Normalize season
    season = other_params.get("season", season)
    if isinstance(season, list) and len(season) == 1:
        season = season[0]

    '''if dataset_key != "playergamelogs_gamelogs":
        other_params["season"] = season
    else:
        logger.debug(f"🔧 Skipping adding 'season' to fetch_params for {dataset_key} (endpoint does not accept it)")'''

    # Defensive warning if no injection values
    injection_keys = {"player_id", "team_id", "game_id"}
    injected_keys_present = any(k in other_params and other_params[k] for k in injection_keys)
    if requires_injection and not injected_keys_present:
        logger.warning(f"⚠️ No player_id, team_id, or game_id provided for injected dataset {dataset_key}.")

    # === Dynamic Expansion Strategy ===
    param_keys_with_lists = [k for k, v in other_params.items() if isinstance(v, list) and len(v) > 0]

    logger.debug(f"📦 Expanding param keys: {param_keys_with_lists}")

    '''if dataset_key.startswith("playervsplayer") and "player_id" in other_params:
        logger.info(f"🔁 Parallel fetching playervsplayer combos for: {dataset_key}")
        player_ids = other_params["player_id"]
        param_keys_with_lists = ["player_id", "vs_player_id"]
        param_combinations = [
            (pid, vs_pid) for pid in player_ids for vs_pid in player_ids if pid != vs_pid
        ]

        fetched_dataframes = parallel_fetch_combinations(
            dataset_key, dataset_config, param_combinations, param_keys_with_lists, season=other_params.get("season")
        )'''
    if dataset_key.startswith("playervsplayer") and "player_id" in other_params:
        logger.info(f"🎯 Filtering player-player combinations for {dataset_key}")
        player_ids = other_params["player_id"]
        param_keys_with_lists = ["player_id", "vs_player_id"]
        param_combinations = [
            (pid, vs_pid) for pid in player_ids for vs_pid in player_ids if pid != vs_pid
        ]
    elif dataset_key.startswith("playerdashpt") and "team_id" in other_params and "player_id" in other_params:
        logger.info(f"🎯 Filtering team-player combinations for {dataset_key}")
        team_to_players = build_team_to_players_map(season, other_params["team_id"])
        param_keys_with_lists = ["team_id", "player_id"]
        param_combinations = [
            (tid, pid)
            for tid in other_params["team_id"]
            for pid in other_params["player_id"]
            if pid in team_to_players.get(tid, [])
        ]
    elif dataset_key.startswith("shotchartdetail") and "team_id" in other_params and "player_id" in other_params:
        logger.info(f"🎯 Filtering team-player combinations for {dataset_key}")
        season = other_params.get("season") or other_params.get("season_nullable")
        team_to_players = build_team_to_players_map(season, other_params["team_id"])
        
        # Always remove 'season' for ShotChartDetail to avoid API errors
        if "season" in other_params:
            del other_params["season"]

        param_keys_with_lists = ["team_id", "player_id"]
        param_combinations = [
            (tid, pid)
            for tid in other_params["team_id"]
            for pid in other_params["player_id"]
            if pid in team_to_players.get(tid, [])
        ]
    elif dataset_key in [
        "teamplayerdashboard_playersseasontotals",
        "teamplayeronoffdetails_playersoffcourt",
        "teamplayeronoffdetails_playersoncourt",
        "teamplayeronoffsummary_playersoncourt",
        "teamplayeronoffsummary_playersoffcourt"
    ] and "team_id" in other_params:
        logger.info(f"🎯 Expanding team_id list into individual fetches for {dataset_key}.")
        param_keys_with_lists = ["team_id"]
        param_combinations = [(tid,) for tid in other_params["team_id"]]

    elif dataset_key.startswith("cumestatsplayer") and "game_ids" in other_params and "player_id" in other_params:
        logger.info(f"🎯 Filtering game-player combinations for {dataset_key}")

        # Build game → players map using PlayerGameLogs
        season_for_map = season or (other_params.get("season") or fetch_params.get("season"))
        game_to_players = build_game_to_players_map(season_for_map, other_params["game_ids"])

        # Filter only actual (game_id, player_id) combos
        all_pairs = [
            (gid, pid)
            for gid in other_params["game_ids"]
            for pid in other_params["player_id"]
            if pid in game_to_players.get(gid, set())
        ]

        # Validate pairs with a quick test fetch to ensure the CumeStatsPlayer endpoint returns data
        param_combinations = []
        for gid, pid in all_pairs:
            try:
                test_df = fetch_dataset(
                    CumeStatsPlayer,
                    dataset_index=dataset_config.get("fetch_params", {}).get("dataset_index", 0),
                    player_id=pid,
                    game_ids=[gid]
                )
                if not test_df.empty:
                    param_combinations.append((pid, [gid]))
            except Exception as e:
                logger.warning(f"⚠️ Failed test fetch for (game_id={gid}, player_id={pid}): {e}")

        # Add this here to align with zip logic during final fetch
        param_keys_with_lists = ["player_id", "game_ids"]

    elif dataset_key.startswith("boxscore") and "game_id" in other_params:
        logger.info(f"🎯 Expanding game_id list into individual fetches for {dataset_key}.")
        param_keys_with_lists = ["game_id"]
        param_combinations = [(gid,) for gid in other_params["game_id"]]

    elif dataset_key == "playergamelog_gamelog" and "player_id" in other_params:
        logger.info(f"🎯 Expanding player_id list into individual fetches for {dataset_key}.")
        param_keys_with_lists = ["player_id"]
        param_combinations = [(pid,) for pid in other_params["player_id"]]

    elif not requires_injection and not param_keys_with_lists:
        logger.info(f"🧩 Dataset {dataset_key} does not require injection and has no list params.")
        param_combinations = [None]
    elif param_keys_with_lists:
        first_key = param_keys_with_lists[0]
        logger.info(f"🔁 Defaulting to single-param iteration over '{first_key}' for {dataset_key}")
        param_combinations = [(val,) for val in other_params[first_key]]
        param_keys_with_lists = [first_key]
    else:
        logger.warning(f"⚠️ No injection params found. Running default fetch with fixed params.")
        param_combinations = [None]

    if not param_combinations:
        logger.warning("⚠️ No valid param combinations found. Defaulting to single fetch.")
        param_combinations = [None]

    # Final normalization pass
    normalized_combinations = []
    for combination in param_combinations:
        if combination is None:
            normalized_combinations.append(None)
        elif isinstance(combination, tuple):
            normalized_combinations.append(tuple(v[0] if isinstance(v, list) and len(v) == 1 else v for v in combination))
        else:
            normalized_combinations.append(combination)

    param_combinations = normalized_combinations

    # **Handling multiple datasets**
    if "datasets" in dataset_config:
        datasets_to_fetch = dataset_config["datasets"]
        merge_type = dataset_config.get("merge_type", "concat")  # 'concat' or 'merge'
        merge_keys = dataset_config.get("merge_keys", [])  # Required if merge_type is 'merge'

        fetched_datasets = []

        for sub_dataset_key in datasets_to_fetch:
            logger.info(f"Fetching sub-dataset: {sub_dataset_key}")
            sub_dataset_config = DATASET_CONFIGS_2.get(sub_dataset_key, {})

            for combination in param_combinations:
                fetch_params = other_params.copy()
                if combination:
                    for i, key in enumerate(param_keys_with_lists):
                        fetch_params[key] = combination[i]  # Assign one parameter value at a time

                logger.debug(f"Fetching {sub_dataset_key} with parameters: {fetch_params}")

                sub_df = fetch_general_dataset_fpwl(
                    dataset_key=sub_dataset_key,
                    column_mapping=column_mapping,
                    season=season,
                    other_params=fetch_params,
                    dataset_parameter_map=dataset_parameter_map,
                    dataset_config=sub_dataset_config
                )

                if sub_df is not None and not sub_df.empty:
                    fetched_datasets.append(sub_df)

        # **Merge datasets if multiple datasets were fetched**
        if fetched_datasets:
            if merge_type == "merge" and merge_keys:
                logger.info(f"Merging datasets on keys: {merge_keys}")
                combined_df = fetched_datasets[0]
                for df in fetched_datasets[1:]:
                    combined_df = combined_df.merge(df, on=merge_keys, how="outer")
            else:  # Default to concatenation
                logger.info("Concatenating datasets")
                combined_df = pd.concat(fetched_datasets, ignore_index=True)
        else:
            logger.warning(f"No valid data fetched for datasets: {datasets_to_fetch}")
            return pd.DataFrame()

        return combined_df

    # Initialize comparison tracking counter and cache for player-vs-player reversal logic
    comparison_counter = 1
    matchup_cache = {}

    # Store each fetched chunk before combining
    fetched_dataframes = []

    for combination in param_combinations:
        try:
            fetch_params = dataset_config.get("fetch_params", {}).copy()

            if combination:
                for i, key in enumerate(param_keys_with_lists):
                    fetch_params[key] = combination[i]

            dataset_callable, dataset_index, required_params = ENDPOINTS_MAP[dataset_key]
            fetch_params["dataset_index"] = dataset_index
            '''if season and dataset_key != "playergamelogs_gamelogs":
                fetch_params["season"] = season
            else:
                if season:
                    logger.debug(f"🔧 Skipping re-adding 'season' to fetch_params for {dataset_key} to avoid API error.")'''

            # Only convert game_ids to list if it's expected by the endpoint
            if "game_ids" in required_params and isinstance(fetch_params.get("game_ids"), str):
                fetch_params["game_ids"] = [fetch_params["game_ids"]]

            # Clean invalid param for shotchartdetail endpoints
            '''if dataset_key.startswith("shotchartdetail") and "season" in fetch_params:
                logger.debug(f"🧹 Removing invalid param 'season' from fetch_params for {dataset_key}")
                del fetch_params["season"]

            if dataset_key.startswith("boxscore") and "season" in fetch_params:
                logger.debug(f"🧹 Removing 'season' from fetch_params for {dataset_key} to avoid API error.")
                fetch_params.pop("season")

            if dataset_key == "playergamelogs_gamelogs":
                if "season" in fetch_params:
                    logger.debug(f"🧹 Removing 'season' from fetch_params for {dataset_key} before fetch_dataset to avoid API error.")
                    fetch_params.pop("season")'''

            logger.debug(f"🧪 Final fetch_params: {fetch_params}")
            logger.debug(f"🛠️ Calling fetch_dataset with:\n{json.dumps(fetch_params, indent=2, default=str)}")

            df = fetch_dataset(dataset_callable, **fetch_params)
                   
            # If no data returned, skip this combination
            if df is None or df.empty:
                logger.warning(f"⚠️ Skipping pair {combination} — no data returned.")
                continue

            if dataset_key == "leaguedashplayershotlocations_shotlocations":
                logger.info("🔧 Flattening MultiIndex columns for shot location dataset...")
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = [
                        '_'.join(c).strip().lower().replace(' ', '_').lstrip('_') 
                        for c in df.columns.values
                    ]
                else:
                    df.columns = [col.lower().replace(' ', '_') for col in df.columns]

            # Drop specified columns if configured
            if "columns_to_drop" in dataset_config:
                logger.info(f"Dropping specified columns for {dataset_key}")
                df = drop_columns(df, dataset_config["columns_to_drop"])

            # Standardize column names based on mapping
            df = standardize_column_mappings(df, column_mapping)

            # Inject standard IDs if required and missing
            if requires_injection:
                if "standard_player_id" not in df.columns and not any(k in df.columns for k in ["GROUP_ID", "PLAYER_ID"]):
                    df = inject_standard_player_id_column(df, **fetch_params)
                if "standard_team_id" not in df.columns:
                    df = inject_standard_team_id_column(df, **fetch_params)
                if "standard_game_id" not in df.columns:
                    if "game_id" not in df.columns:
                        df = inject_standard_game_id_column(df, **fetch_params)
                    else:
                        logger.debug("Skipping game_id injection — 'game_id' column already exists.")
                if "standard_season" not in df.columns:
                    df = inject_standard_season_column(df, **fetch_params)

            # Handle edge case for infographic_fanduelplayer_fanduelplayer
            if is_target_dataset or dataset_key == "infographicfanduelplayer_fanduelplayer":
                if dataset_key == "infographicfanduelplayer_fanduelplayer":
                    # Ensure standard_game_id exists
                    if "standard_game_id" not in df.columns:
                        df = inject_standard_game_id_column(df, **fetch_params)
                        logger.debug("🆔 Injected standard_game_id into infographic dataset.")

                # Fallback inference for standard_season
                if "standard_season" not in df.columns and "standard_game_id" in df.columns:
                    try:
                        inferred = infer_season_from_game_id(str(df["standard_game_id"].iloc[0]))
                        if inferred:
                            df["standard_season"] = inferred
                            logger.debug(f"📅 Inferred and injected standard_season '{inferred}' from standard_game_id.")
                    except Exception as e:
                        logger.warning(f"⚠️ Failed to infer season from game_id: {e}")

                # Extra safety pass — apply inference to all rows if needed
                if "standard_game_id" in df.columns and "standard_season" not in df.columns:
                    logger.info("🧠 Inferring 'standard_season' for all rows...")
                    try:
                        df["standard_season"] = df["standard_game_id"].apply(infer_season_from_game_id)
                        logger.debug(f"✅ Injected 'standard_season'. Sample: {df['standard_season'].dropna().unique()[:5]}")
                    except Exception as e:
                        logger.warning(f"⚠️ Bulk inference failed for standard_season: {e}")

            if dataset_key in ("gamerotation_awayteam", "gamerotation_hometeam"):
                if "standard_game_id" in df.columns:
                    df["standard_season"] = df["standard_game_id"].apply(infer_season_from_game_id)
                    logger.info(f"🧠 Inferred 'standard_season' for {dataset_key} using standard_game_id.")
                else:
                    logger.warning(f"⚠️ 'standard_game_id' column not found in {dataset_key}, could not infer season.")

            if dataset_key in {"gamerotation_hometeam", "gamerotation_awayteam"}:
                if {"standard_player_first", "standard_player_last"}.issubset(df.columns):
                    df["standard_player_name"] = df["standard_player_first"].astype(str) + " " + df["standard_player_last"].astype(str)
                    logger.info(f"✅ Combined player first + last name → standard_player_name for {dataset_key}.")

            # Inject GP/MIN from gamesplits if dataset qualifies
            if dataset_key.startswith("playerdashboardbyshootingsplits") and "standard_player_id" in df.columns:
                df = inject_gp_and_min_from_gamesplits(df, dataset_key, fetch_params)

            if dataset_key == "leaguedashplayershotlocations_shotlocations" and "standard_player_id" in df.columns:
                df = inject_gp_and_min_from_leaguedashplayerstats(df, dataset_key, fetch_params)

            # Automatically halt if any requested game_ids are skipped
            '''if "game_id" in fetch_params:
                requested_game_ids = set(fetch_params["game_id"] if isinstance(fetch_params["game_id"], list) else [fetch_params["game_id"]])
                fetched_game_ids = set(df["game_id"].unique() if "game_id" in df.columns else df["standard_game_id"].unique())
                missing_game_ids = requested_game_ids - fetched_game_ids
                if missing_game_ids:
                    logger.error(f"❌ Missing game_ids: {sorted(missing_game_ids)}")
                    raise ValueError(f"Aborting — {len(missing_game_ids)} game_ids were skipped or dropped.")'''

            # Define special merge keys for symmetric player-vs-player datasets
            MERGE_KEYS_MAP = {
                "playervsplayer_onoffcourt": ["standard_player_id", "standard_vs_player_id", "standard_court_status", "standard_season"],
                "playervsplayer_shotdistanceoncourt": ["standard_player_id", "standard_vs_player_id", "standard_shot_distance_oncourt", "standard_court_status", "standard_season"],
                "playervsplayer_shotdistanceoffcourt": ["standard_player_id", "standard_vs_player_id", "standard_shot_distance_offcourt", "standard_court_status", "standard_season"],
                "playervsplayer_shotareaoncourt": ["standard_player_id", "standard_vs_player_id", "standard_shot_area_oncourt", "standard_court_status", "standard_season"],
                "playervsplayer_shotareaoffcourt": ["standard_player_id", "standard_vs_player_id", "standard_shot_area_offcourt", "standard_court_status", "standard_season"],
            }

            # Matchup-aware bidirectional player-vs-player merging
            if dataset_key in MERGE_KEYS_MAP:  
                logger.info(f"🧠 Starting Matchup-aware bidirectional player-vs-player merging.")
                merge_keys = MERGE_KEYS_MAP[dataset_key]

                if df.empty:
                    logger.warning(f"Fetched DataFrame is empty for {dataset_key}, skipping caching/merge.")
                    continue

                try:
                    player_id = df["standard_player_id"].iloc[0]
                    vs_player_id = df["standard_vs_player_id"].iloc[0]
                except Exception:
                    logger.warning("Missing player or vs_player ID. Skipping merge.")
                    continue

                if player_id == vs_player_id:
                    logger.info(f"Skipping self-matchup for player_id={player_id}")
                    continue

                # Build both keys: one normal, one reversed
                matchup_key = tuple(df[k].iloc[0] for k in merge_keys)
                reverse_key = tuple(
                    df[k.replace("vs_", "")].iloc[0] if "vs_" in k else (
                        vs_player_id if k == "standard_player_id" else (
                            player_id if k == "standard_vs_player_id" else df[k].iloc[0]
                        )
                    )
                    for k in merge_keys
                )

                if reverse_key in matchup_cache:
                    reverse_df = matchup_cache.pop(reverse_key)

                    # Normalize both sides BEFORE merge to ensure consistency
                    df = normalize_vs_player_name_format(df)
                    reverse_df = normalize_vs_player_name_format(reverse_df)

                    logger.info(f"Merging {matchup_key} with reverse {reverse_key}")
                    df = merge_playervsplayer_generic_matchups(df, reverse_df, merge_keys)
                    fetched_dataframes.append(df)

                else:
                    matchup_cache[matchup_key] = df
                    logger.info(f"Cached {matchup_key}, waiting for reverse match.")
                    df = None
                    continue

            # Optional cleanup: unmatched reverse pairs
            if dataset_key in MERGE_KEYS_MAP and matchup_cache:
                logger.warning(f"{len(matchup_cache)} unmatched player-vs-player pairs remain in cache.")

            # Handle comparison ID use cases
            if dataset_key == "playercompare_overallcompare":
                df["comparison_id"] = comparison_counter
                logger.info(f"Assigned `comparison_id` {comparison_counter} to fetched rows.")
                df = inject_standard_player_id_column(df, **fetch_params)
                comparison_counter += 1

            if dataset_key == "playervsplayer_overall":
                df["comparison_id"] = comparison_counter
                logger.info(f"Assigned `comparison_id` {comparison_counter} to fetched rows.")                                                                                                                          
                comparison_counter += 1

            # Win probability enrichment
            if dataset_key == "winprobabilitypbp_winprobpbp":
                logger.info("Enriching win probability dataset with play-level features...")
                df = extract_play_description_features(df, game_id=fetch_params.get("game_id"))
            
            # Inject opponent stats into team-level boxscore datasets
            if dataset_key in [
                "boxscoretraditionalv2_teamstats",
                "boxscoreadvancedv2_teamstats",
                "boxscoremiscv2_teamstats",
                "boxscorefourfactorsv2_teamstats",
                "boxscoreusagev2_teamstats",
                "boxscorehustlev2_teamstats",
                "boxscoreplayertrackv2_teamstats",
                "boxscorescoringv2_teamstats"
            ]:
                logger.info(f"Injecting opponent stats into team stats for {dataset_key}...")
                df = add_team_matchup_opponent_stats(df)

            # Boxscore player stat context enrichment
            if dataset_key.startswith("boxscore") and "playerstats" in dataset_key:
                logger.info("Enriching boxscore player stats with summary context...")
                df = enrich_boxscore_player_stats_with_summary(df, game_id=fetch_params.get("game_id"))

            # Boxscore team stat context enrichment
            if dataset_key.startswith("boxscore") and "teamstats" in dataset_key:
                logger.info("Enriching boxscore team stats with summary context...")
                df = enrich_boxscore_team_stats_with_summary(df, game_id=fetch_params.get("game_id"))

            # Opponent team logic
            if dataset_key in ["playerfantasyprofile_opponent", "gamerotation_hometeam", "gamerotation_awayteam",
                                "boxscoretraditionalv2_playerstats", "boxscoreadvancedv2_playerstats", "boxscorefourfactorsv2_playerstats",
                                "boxscorehustlev2_playerstats", "boxscoremiscv2_playerstats", "boxscoreplayertrackv2_playerstats",
                                "boxscorescoringv2_playerstats", "boxscoreusagev2_playerstats", "boxscoredefensivestatsv2_playerstats",
                                "boxscorematchupsv3_playerstats", "playergamelogs_gamelogs", "playergamelog_gamelog", "playerindex_playerindex",
                                "infographicfanduelplayer_fanduelplayer", "playerdashptpass_passesreceived", "playerdashptpass_passesmade",
                                "shotchartdetail_shotchartdetail"]:
                logger.info("Injecting opponent team IDs for opponent fantasy profile dataset...")
                df = add_opponent_team_id(df)

            # Add team id and enrich
            if dataset_key == "cumestatsplayer_gamebygamestats":
                logger.info("Injecting opponent team IDs for cumestatsplayer_gamebygamestats...")
                df = add_opponent_team_id(df)

                #logger.info("Enriching cumestatsplayer_gamebygamestats with BoxScoreSummary context...")
                #df = enrich_boxscore_player_stats_with_summary(df, game_id=fetch_params.get("game_id") or fetch_params.get("game_ids"))

            # Add season column
            '''if dataset_key == "cumestatsplayer_totalplayerstats":
                logger.info("Injecting season ID for cumestatsplayer_totalplayerstats...")

                if "standard_game_id" in df.columns:
                    df["standard_season"] = df["standard_game_id"].apply(infer_season_from_game_id)
                elif "game_id" in df.columns:
                    df["standard_season"] = df["game_id"].apply(infer_season_from_game_id)
                else:
                    logger.warning("⚠️ No game ID column found — cannot infer season.")'''
                    
            if dataset_key in ["playerdashptpass_passesmade", "playerdashptpass_passesreceived", "playerdashptreb_overall",
                               "playerdashptreb_numcontested", "playerdashptreb_shottype", "playerdashptreb_shotdistance",
                               "playerdashptreb_rebdistance", "playerdashptshots_overall", "playerdashptshots_assistedshot",
                               "playerdashptshots_shotclockrange", "playerdashptshots_dribblerange", "playerdashptshots_closedefdistrange",
                               "playerdashptshots_touchtimerange"]:
                for col in ["standard_player_name", "standard_teammate_player_name"]:
                    if col in df.columns:
                        df[col] = df[col].astype(str).apply(
                            lambda name: " ".join(name.split(", ")[::-1]) if ", " in name else name
                        )

            if "seasonrankings" in dataset_key:
                df.replace("NR", np.nan, inplace=True)

            if dataset_key == "boxscorematchupsv3_playerstats":
                if {"standard_player_first_name_off", "standard_player_last_name_off"}.issubset(df.columns):
                    df["standard_player_name"] = df["standard_player_first_name_off"].astype(str) + " " + df["standard_player_last_name_off"].astype(str)
                    logger.info("✅ Combined offensive player first + last name → standard_player_name.")

                if {"standard_player_first_name_def", "standard_player_last_name_def"}.issubset(df.columns):
                    df["standard_vs_player_name"] = df["standard_player_first_name_def"].astype(str) + " " + df["standard_player_last_name_def"].astype(str)
                    logger.info("✅ Combined defensive player first + last name → standard_vs_player_name.")

            # Add coach info for eligible player tracking datasets
            if dataset_key in [
                "playerdashptpass_passesmade", "playerdashptpass_passesreceived", "playerdashptreb_numcontested", 
                "playerdashptreb_overall", "playerdashptreb_rebdistance", "playerdashptreb_shotdistance",
                "playerdashptreb_shottype", "playerdashptshotdefend_defendingshots", "playerdashptshots_overall",
                "playerdashptshots_assistedshot", "playerdashptshots_shotclockrange", "playerdashptshots_dribblerange",
                "playerdashptshots_closedefdistrange", "playerdashptshots_touchtimerange",
                "teamdashlineups_overall", "teamdashlineups_lineups", "teamdashlineups_lineups_2", "teamdashptpass_passesreceived",
                "teamdashptpass_passesmade", "teamdashptreb_overallrebounding", "teamdashptreb_shottyperebounding",
                "teamdashptreb_numcontestedrebounding", "teamdashptreb_shotdistancerebounding", "teamdashptreb_rebdistancerebounding",
                "teamdashptshots_generalshooting", "teamdashptshots_shotclockshooting", "teamdashptshots_dribbleshooting",
                "teamdashptshots_closestdefendersshootingtotal", "teamdashptshots_closestdefendershooting", "teamdashptshots_touchtimeshooting",
                "teamgamelog_teamgamelog", "teamplayerdashboard_teamoverall",
                "teamplayerdashboard_playersseasontotals", "teamplayeronoffdetails_overall", "teamplayeronoffdetails_playersoncourt",
                "teamplayeronoffdetails_playersoffcourt", "teamplayeronoffsummary_overall", "teamplayeronoffsummary_playersoncourt",
                "teamplayeronoffsummary_playersoffcourt", "teamvsplayer_overall", "teamvsplayer_vsplayeroverall",
                "teamvsplayer_onoffcourt", "teamvsplayer_shotdistanceoverall", "teamvsplayer_shotareaoverall", "teamvsplayer_shotareaoffcourt",
                "teamvsplayer_shotareaoncourt", "teamvsplayer_shotdistanceoffcourt", "teamvsplayer_shotdistanceoncourt",
                "leagueplayerondetails_playersoncourt", "teamdashboardbygeneralsplits_overall", "teamdashboardbygeneralsplits_location",
                "teamdashboardbygeneralsplits_winslosses", "teamdashboardbygeneralsplits_month", "teamdashboardbygeneralsplits_prepostallstar",
                "teamdashboardbygeneralsplits_daysrest", "teamdashboardbyshootingsplits_overall", "teamdashboardbyshootingsplits_shot5ft",
                "teamdashboardbyshootingsplits_shot8ft", "teamdashboardbyshootingsplits_shotarea", "teamdashboardbyshootingsplits_assistedshot",
                "teamdashboardbyshootingsplits_shottype", "teamdashboardbyshootingsplits_assistedby"
            ]:
                logger.info(f"Enriching {dataset_key} with head coach info...")

                team_id = fetch_params.get("team_id")
                season_val = fetch_params.get("season")

                if team_id is None and "standard_team_id" in df.columns:
                    team_ids = df["standard_team_id"].dropna()
                    if not team_ids.empty:
                        team_id = team_ids.iloc[0]
                    else:
                        logger.warning("No team_id found in 'standard_team_id' column.")

                if season_val is None and "standard_season" in df.columns:
                    season_values = df["standard_season"].dropna()
                    if not season_values.empty:
                        season_val = season_values.iloc[0]
                    else:
                        logger.warning("No season found in 'standard_season' column.")

                if team_id is not None and season_val is not None:
                    df = enrich_with_coach_info_for_team2(df, team_id=int(team_id), season=season_val)
                else:
                    logger.warning(f"❌ Cannot enrich {dataset_key} with coach info — missing team_id or season.")

            # Add game type from ID
            if "standard_game_id" in df.columns:
                df["standard_game_type"] = df["standard_game_id"].astype(str).apply(infer_game_type_from_id)

            # Handle 'min' column: convert time string to float minutes
            if "min" in df.columns:
                df = standardize_min_column(df, column_mapping)
                df["min"] = df["min"].apply(
                    lambda x: float(x.split(":")[0]) + float(x.split(":")[1]) / 60
                    if isinstance(x, str) and ":" in x else pd.to_numeric(x, errors="coerce")
                )

            if preprocess_params and "preprocess_func" in preprocess_params:
                preprocess_func = preprocess_params["preprocess_func"]
                logger.info(f"🛠️ Running general preprocessing for '{dataset_key}' using {preprocess_func.__name__}")
                
                preprocess_params["dataset_key"] = dataset_key  # Inject dataset_key for conditional logic
                df = preprocess_func(df, **preprocess_params)
                if df.empty:
                    logger.warning(f"⚠️ Skipping dataset '{dataset_key}' — empty after preprocessing.")
                    return df.iloc[0:0]  # Return an empty but valid DataFrame

                logger.debug(f"✅ Dataset shape after general preprocessing: {df.shape}")
                logger.debug(f"Updated columns: {df.columns.tolist()}")

            # Final check before appending
            if df is None or df.empty:
                logger.warning(f"No data fetched for parameters: {fetch_params}")
                continue

            fetched_dataframes.append(df)
            logger.info(f"✅ Feature and target merged successfully. Final shape: {df.shape}")

            # Throttle requests to avoid rate limits
            logger.debug("⏳ Sleeping to respect API limits...")
            time.sleep(random.uniform(0.1, 0.5)) 

        except KeyError as e:
            logger.error(f"Key error while fetching data for {fetch_params}: {e}")
        except Exception as e:
            logger.error(f"Unexpected error while fetching data for {fetch_params}: {e}")

    # Filter only valid dataframes
    fetched_dataframes = [df for df in fetched_dataframes if df is not None and not df.empty]

    if not fetched_dataframes:
        logger.error(f"No valid data fetched for dataset_key: {dataset_key}.")
        return pd.DataFrame()

    # Combine all valid fetched DataFrames
    combined_df = pd.concat(fetched_dataframes, ignore_index=True)

    #selected_cols = ["standard_player_id", "min", "pts", "fg_pct"]  # or whatever you want to see
    #logger.debug(f"Final combined DataFrame for {dataset_key} (selected columns):\n{combined_df[selected_cols].head(20)}")

    # Final preprocessing pass for cumestatsplayer datasets
    if dataset_key.startswith("cumestatsplayer") and preprocess_params and "preprocess_func" in preprocess_params:
        final_preprocess_func = preprocess_params["preprocess_func"]
        logger.info(f"🧹 Running final preprocessing for '{dataset_key}' (full dataset) using {final_preprocess_func.__name__}")
        combined_df = final_preprocess_func(combined_df, **preprocess_params)
        logger.debug(f"✅ Final dataset shape after preprocessing: {combined_df.shape}")

    # run final preprocessing on the full combined_df
    if dataset_key.startswith("playervsplayer"):
        final_preprocess_func = preprocess_params["preprocess_func"]
        logger.info(f"🔁 Re-running preprocessing on combined_df (all {combined_df.shape[0]} rows)")
        combined_df = final_preprocess_func(combined_df, **preprocess_params)
        logger.info(f"✅ Post-merge preprocessing complete. Shape: {combined_df.shape}")


    # Drop duplicates for specific matchup-based datasets
    if dataset_key == "playervsplayer_onoffcourt":
        logger.info("Dropping duplicate matchup rows for playervsplayer_onoffcourt...")
        combined_df = combined_df.drop_duplicates(
            subset=["standard_player_id", "standard_vs_player_id", "standard_court_status"]
        )

    # Handle duplicate columns after merges
    if combined_df.shape[1] != len(set(combined_df.columns)):
        logger.warning("🔁 Duplicate columns detected after merging. Removing duplicates.")
        combined_df = combined_df.loc[:, ~combined_df.columns.duplicated()]

    logger.info(f"Combined fetched DataFrame shape: {combined_df.shape}")

    # Column name formatting
    if isinstance(combined_df.columns, pd.MultiIndex):
        combined_df.columns = ["_".join(col).strip().lower().replace(" ", "_") for col in combined_df.columns.values]
    else:
        combined_df.columns = [col.lower().replace(" ", "_") for col in combined_df.columns]

    # Standardize core ID columns
    combined_df = standardize_player_id_columns(combined_df, column_mapping)
    combined_df = standardize_team_id_columns(combined_df, column_mapping)
    combined_df = standardize_game_id_columns(combined_df, column_mapping)

    logger.debug(
        f"Checking injection: requires_injection={requires_injection}, "
        f"standard_player_id in columns={'standard_player_id' in combined_df.columns}, "
        f"standard_group_id in columns={'standard_group_id' in combined_df.columns}"
    )

    # Inject missing ID columns from fetch_params if needed
    id_injections = {
        "standard_player_id": ["PLAYER_ID", "player_id", "playerId", "personId", "CLOSE_DEF_playerId", "Player_ID"],
        "standard_team_id": ["TEAM_ID", "teamId", "Team_ID", "HOME_TEAM_ID", "VISITOR_TEAM_ID"],
        "standard_game_id": ["GAME_ID", "game_id", "Game_ID", "GAMEid", "gameId"]
    }

    if isinstance(combined_df, pd.DataFrame) and not combined_df.empty:
        for std_col, variations in id_injections.items():
            if std_col not in df.columns:
                for var in variations:
                    if var in fetch_params:
                        df[std_col] = fetch_params[var]
                        logger.debug(f"Injected '{std_col}' from fetch_params[{var}] = {fetch_params[var]}")
                        break
            else:
                logger.debug(f"'{std_col}' already exists in {dataset_key}, skipping injection.")

    # Inject static values defined in dataset config
    if "add_columns" in dataset_config:
        for col_name, col_value in dataset_config["add_columns"].items():
            logger.info(f"Adding static column '{col_name}' = '{col_value}' for dataset {dataset_key}")
            combined_df[col_name] = col_value

    # Drop any final columns if specified
    if "columns_to_drop" in dataset_config:
        logger.info(f"Dropping specified columns for {dataset_key}")
        combined_df = drop_columns(combined_df, dataset_config["columns_to_drop"])

    # Normalize season format if provided as a list
    if isinstance(season, list):
        if len(season) == 1:
            season = season[0]
        else:
            logger.warning(f"⚠️ Unexpected season format (len={len(season)}): {season}")
            season = str(season[0])  # fallback

    # Filter rows to match expected season
    if season and "standard_season" in combined_df.columns:
        expected_season = season if "-" in season else f"{season}-{str(int(season) + 1)[-2:]}"
        before_filter = len(combined_df)
        combined_df = combined_df[combined_df["standard_season"] == expected_season]
        after_filter = len(combined_df)
        logger.debug(f"Filtered for season {expected_season}. Rows before: {before_filter}, after: {after_filter}")

    # Standardize binary starter/bench label if present
    if "standard_starters_bench" in combined_df.columns:
        try:
            combined_df["standard_starters_bench"] = combined_df["standard_starters_bench"].map({"Starters": 1, "Bench": 0})
            logger.debug("Standardized 'standard_starters_bench' column.")
        except Exception as e:
            logger.warning(f"Failed to standardize 'standard_starters_bench': {e}")

    logger.debug(f"Updated columns: {combined_df.columns.tolist()}")

    # Final dataset shape
    logger.info(f"✅ Feature and target merged successfully. Final shape: {combined_df.shape}")
    logger.debug(f"Final combined DataFrame for {dataset_key}:\n{combined_df.head(20)}")

    return combined_df


def fetch_specific_target_variable(
    dataset_df,
    target_dataset_keys,
    column_mappings,
    target_variable,
    target_type,
    main_dataset_key=None,
    target_transformation=None,
    fetch_params=None,
    season=None,
    merge_config=None,
    dataset_config=None,
):
    """
    Fetches and processes a target variable from specific datasets and merges it with the main dataset.

    Args:
        dataset_df (pd.DataFrame): The main dataset for which the target variable is required.
        target_dataset_keys (list): List of dataset keys used to fetch the target variable.
        column_mappings (dict): Mapping for standardizing column names like player IDs or team IDs.
        target_variable (str): The target variable to fetch (e.g., 'win_result', 'cumulative_fantasy_points').
        target_type (str): The type of target ('classification' or 'regression').
        target_transformation (callable, optional): Transformation function for the target variable.
        fetch_params (dict, optional): Parameters for fetching datasets.
        season (str, optional): The season for filtering data.
        merge_config (dict, optional): Configuration for merge behavior (keys, alignment rules).
        dataset_config (dict, optional): The dataset configuration from DATASET_CONFIGS.

    Returns:
        pd.DataFrame: A DataFrame containing the target variable aligned with the dataset.
    """
    if fetch_params is None:
        fetch_params = {}
    if merge_config is None:
        merge_config = {}
    if dataset_config is None:
        dataset_config = {}

    from nba_ml.core.general_model import DATASET_CONFIGS_2

    logger.debug(f"✅✅✅Fetching target variable '{target_variable}' from datasets: {target_dataset_keys}✅✅✅")

    fetched_datasets = []
    requires_injection = dataset_config.get("requires_injection", False)

    # EARLY GUARD: Handle empty dataset_df
    if dataset_df is None or dataset_df.empty:
        logger.warning(f"⚠️ Feature dataset is empty. Skipping target merge for '{target_variable}'.")
        return dataset_df

    # Case 1: Already contains target
    if target_variable in dataset_df.columns:
        logger.info(f"Target variable '{target_variable}' is already present in dataset.")
        return dataset_df
    
    # Case 1.5: Custom target fetch function
    custom_func_name = dataset_config.get("target_variable_config", {}).get("custom_target_fetch_func", None)
    if custom_func_name:
        logger.info(f"⚙️ Using custom target fetch func '{custom_func_name}' for '{main_dataset_key}'")
        custom_func = globals().get(custom_func_name)

        if custom_func is None:
            logger.error(f"❌ Custom fetch function '{custom_func_name}' not found in global scope.")
            return dataset_df

        try:
            sig = signature(custom_func)
            accepted_params = set(sig.parameters)

            # === Universal context that might be useful ===
            full_context = {
                "dataset_df": dataset_df.copy(),
                "target_df": dataset_df.copy(),  # legacy compatibility
                "main_dataset_key": main_dataset_key,
                "fetch_params": fetch_params,
                "season": fetch_params.get("season"),
                "player_ids": fetch_params.get("player_id"),
                "timeout": fetch_params.get("timeout", 60),
                "dataset_config": dataset_config,
            }

            # === Pass only the params that are accepted ===
            kwargs = {k: v for k, v in full_context.items() if k in accepted_params}

            logger.debug(f"🛠️ Calling '{custom_func_name}' with: {list(kwargs.keys())}")
            updated_df = custom_func(**kwargs)

            if updated_df is None or updated_df.empty:
                logger.warning(f"⚠️ Custom fetch function '{custom_func_name}' returned empty DataFrame.")
                return dataset_df

            logger.debug(f"✅ Custom fetch function '{custom_func_name}' returned {len(updated_df)} rows.")

            # === Merge target back into dataset_df dynamically ===
            merge_keys = ["standard_player_id", "standard_game_id"]
            available_merge_keys = [k for k in merge_keys if k in dataset_df.columns and k in updated_df.columns]

            if not available_merge_keys:
                logger.error(f"❌ No shared merge keys between original dataset and result of '{custom_func_name}'. Cannot merge.")
                return dataset_df

            dataset_df = dataset_df.merge(
                updated_df[available_merge_keys + [target_variable]],
                on=available_merge_keys,
                how="left"
            )

            logger.info(f"✅ Merged custom target '{target_variable}' back into dataset using keys {available_merge_keys}. Non-null rows: {dataset_df[target_variable].notna().sum()} / {len(dataset_df)}")
            return dataset_df 
        
        except Exception as e:
            logger.error(f"❌ Error running custom fetch function '{custom_func_name}': {e}")
            return dataset_df

    # Case 2: Fetch from external target dataset(s)
    if target_dataset_keys:
        logger.info("*** FETCHING TARGET DATASET KEY DATASET ***")
        for target_key in target_dataset_keys:
            if not target_key:
                logger.warning(f"Skipping empty target dataset key: {target_key}")
                continue

            if target_key == "fantasywidget_fantasywidgetresult":
                logger.info(f"Removing 'player_id' and 'team_id' from fetch_params for {target_key}.")
                fetch_params.pop("player_id", None)

            if target_key == "playerdashboardbygamesplits_overall":
                logger.info(f"Removing 'team_id' from fetch_params for {target_key}.")
                fetch_params.pop("team_id", None)

            logger.info(f"✅Fetching data from target dataset: {target_key}")
            target_dataset_config = DATASET_CONFIGS_2.get(target_key, {})

            try:
                target_df = fetch_general_dataset_fpwl(
                    dataset_key=target_key,
                    column_mapping=column_mappings,
                    #season=season,
                    other_params=fetch_params,
                    dataset_config=target_dataset_config,
                    is_target_dataset=True
                )

                if target_df is None or target_df.empty:
                    logger.warning(f"No data fetched for {target_key}. Skipping...")
                    continue

                logger.debug(f"Fetching target data with parameters: {fetch_params}")

                # Flatten columns
                if isinstance(target_df.columns, pd.MultiIndex):
                    target_df.columns = ["_".join(col).strip().lower().replace(" ", "_") for col in target_df.columns.values]
                else:
                    target_df.columns = [col.lower().replace(" ", "_") for col in target_df.columns]

                # Inject season if needed
                if "standard_season" not in target_df.columns:
                    try:
                        target_df = inject_standard_season_column(target_df, **fetch_params)
                        logger.debug("Injected 'standard_season' column into fantasy dataset.")
                    except ValueError as e:
                        logger.error(f"Error during 'standard_season' injection for fantasy dataset: {e}")
                        return pd.DataFrame()

                # Standardize IDs
                target_df = standardize_player_id_columns(target_df, column_mappings)
                target_df = standardize_team_id_columns(target_df, column_mappings)

                # Rename logic for assisted-by
                if target_key == "fantasywidget_fantasywidgetresult" and "standard_player_id" not in target_df.columns:
                    rename_mapping = {
                        "standard_assisted_by_player_id": "standard_player_id",
                        "standard_assisted_by_player_name": "standard_player_name"
                    }
                    existing_columns = target_df.columns.tolist()
                    columns_to_rename = {k: v for k, v in rename_mapping.items() if k in existing_columns}
                    if columns_to_rename:
                        target_df.rename(columns=columns_to_rename, inplace=True)
                        logger.info(f"Renamed columns: {columns_to_rename}")
                    else:
                        logger.warning("No matching columns found for renaming in target_df.")

                # Only inject if missing
                if requires_injection:
                    if "standard_player_id" not in target_df.columns and "standard_group_id" not in target_df.columns:
                        target_df = inject_standard_player_id_column(target_df, **fetch_params)
                    if "standard_team_id" not in target_df.columns:
                        target_df = inject_standard_team_id_column(target_df, **fetch_params)
                    if "standard_game_id" not in target_df.columns:
                        target_df = inject_standard_game_id_column(target_df, **fetch_params)

                logger.debug(f"Target dataset columns after standardization: {target_df.columns.tolist()}")

                # Dataset-specific logic
                if "boxscoresummaryv2_linescore" in target_dataset_keys:
                    target_df = calculate_win_result(target_df)

                if target_key == "playerdashboardbygeneralsplits_overall":
                    dataset_df = calculate_player_points(dataset_df, target_df, main_dataset_key)

                if target_key == "teamdashboardbygeneralsplits_overall":
                    dataset_df = calculate_team_contribution_scores(dataset_df, target_df, main_dataset_key)

                if main_dataset_key in ("teamdashptreb_numcontestedrebounding", "teamdashptreb_rebdistancerebounding", 
                                        "teamdashptreb_shotdistancerebounding", "teamdashptreb_shottyperebounding", 
                                        "teamdashptreb_overallrebounding"):
                    dataset_df = calculate_teamdashptreb_target_variable(dataset_df, target_df, main_dataset_key)

                if main_dataset_key in ("teamdashptshots_closestdefendersshootingtotal", "teamdashptshots_closestdefendershooting",
                                        "teamdashptshots_dribbleshooting", "teamdashptshots_generalshooting", 
                                        "teamdashptshots_shotclockshooting", "teamdashptshots_touchtimeshooting"):
                    dataset_df = calculate_teamdashptshots_target_variable(dataset_df, target_df, main_dataset_key)

                # Pass merging logic
                if main_dataset_key in ["playerdashptpass_passesmade", "playerdashptpass_passesreceived"]:
                    total_passes = target_df.groupby("standard_player_id")["pass"].sum().rename("total_passes")
                    total_ast = target_df.groupby("standard_player_id")["ast"].sum().rename("total_ast")
                    target_df = target_df.merge(total_passes, on="standard_player_id", how="left")
                    target_df = target_df.merge(total_ast, on="standard_player_id", how="left")
                    dataset_df = dataset_df.merge(
                        target_df[["standard_player_id", "total_ast", "total_passes"]],
                        on="standard_player_id",
                        how="left"
                    )

                # Ensure target variable exists
                if target_variable not in target_df.columns:
                    logger.warning(f"Target variable '{target_variable}' is missing in {target_key}. Skipping merge.")
                    continue

                if target_variable in dataset_df.columns:
                    non_null_count = dataset_df[target_variable].notna().sum()
                    logger.info(f"✅ '{target_variable}' now in dataset with {non_null_count}/{len(dataset_df)} non-null rows.")
                else:
                    logger.warning(f"⚠️ '{target_variable}' still missing after fetch and merge for Task 2.")

                fetched_datasets.append(target_df)
                logger.info(f"Appended dataset for {target_key} to `fetched_datasets`.")
            except Exception as e:
                logger.error(f"Error fetching target dataset {target_key}: {e}")
                continue

    # Case 3: Merge all fetched targets
    if fetched_datasets:
        logger.info(f"Merging {len(fetched_datasets)} target datasets for variable '{target_variable}'.")
        target_df = pd.concat(fetched_datasets, ignore_index=True) if len(fetched_datasets) > 1 else fetched_datasets[0]

        '''if "playerdashboardbyshootingsplits_assistedshot" in target_dataset_keys:
            target_df = calculate_playmaker_fantasy_pts(target_df)'''

        this_merge_config = DATASET_CONFIGS_2.get(main_dataset_key, {}).get("merge_config", {})
        requested_merge_keys = this_merge_config.get("custom_merge_keys", ["standard_game_id", "standard_team_id"])

        existing_merge_keys = []
        for key in requested_merge_keys:
            if key in dataset_df.columns and key in target_df.columns:
                existing_merge_keys.append(key)
            else:
                logger.warning(f"⚠️ Merge key '{key}' not found in both datasets — skipping it.")

        if not existing_merge_keys:
            logger.error(f"❌ No valid merge keys between feature dataset and target for {main_dataset_key}. Skipping merge.")
            return dataset_df

        logger.info(f"✅ Using merge keys: {existing_merge_keys}")

        pre_merge_game_ids = set(dataset_df["standard_game_id"]) if "standard_game_id" in dataset_df.columns else set()
        for key in existing_merge_keys:
            if key in dataset_df.columns and key in target_df.columns:
                dtype_df = dataset_df[key].dtype
                dtype_target = target_df[key].dtype

                if dtype_df != dtype_target:
                    logger.warning(f"⚠️ Mismatch on key '{key}': dataset_df={dtype_df}, target_df={dtype_target}. Aligning to string for safety.")
                    dataset_df[key] = dataset_df[key].astype(str)
                    target_df[key] = target_df[key].astype(str)

        dataset_df = dataset_df.merge(target_df[existing_merge_keys + [target_variable]], on=existing_merge_keys, how="inner")

        matched_rows = dataset_df[target_variable].notna().sum()
        logger.info(f"✅ Feature and target merged. {matched_rows}/{len(dataset_df)} rows have non-null '{target_variable}'.")

        if "standard_game_id" in target_df.columns and pre_merge_game_ids:
            post_merge_game_ids = set(dataset_df["standard_game_id"])
            dropped_game_ids = pre_merge_game_ids - post_merge_game_ids
            if dropped_game_ids:
                logger.warning(f"⚠️ {len(dropped_game_ids)} game_ids were dropped. Sample: {list(dropped_game_ids)[:5]}")

        dataset_df = dynamic_merge_general(
            dataset_df=dataset_df,
            target_df=target_df,
            target_variable=target_variable,
            custom_merge_keys=existing_merge_keys,
            merge_config=None
        )

    # Case 4: Apply transformation
    if target_transformation:
        logger.info(f"(target)Applying transformation for '{target_variable}'.")
        try:
            dataset_df[target_variable] = dataset_df.apply(target_transformation, axis=1)
            logger.info(f"Successfully applied transformation for '{target_variable}'.")
        except Exception as e:
            logger.error(f"Error applying transformation: {e}")
            return dataset_df

    # Final null handling
    if target_variable in dataset_df.columns:
        if target_type == "regression":
            dataset_df[target_variable] = dataset_df[target_variable].fillna(0)
        elif target_type == "classification":
            dataset_df[target_variable] = dataset_df[target_variable].fillna("Unknown")
        logger.info(f"Final shape after adding target '{target_variable}': {dataset_df.shape}")
        return dataset_df

    logger.warning(f"No valid target data was fetched or transformed. Returning original dataset.")
    return dataset_df
    



# FETCH SPECIFIC TARGET VARIABLES CODE - CALCULATE FUNCTIONS


def calculate_win_result(target_df):
    """
    Calculate win/loss target variable based on final scores.
    Args:
        target_df (pd.DataFrame): Dataframe containing team scores per game.
    Returns:
        pd.DataFrame: Dataframe with win/loss column added.
    """
    if target_df is None or target_df.empty:
        logger.error("calculate_win_result received an empty DataFrame. Returning original.")
        return pd.DataFrame()

    # Align opponent points by self-joining on `game_id`
    opponent_scores = target_df.rename(
        columns={"standard_team_id": "opponent_team_id", "pts": "opponent_pts"}
    )[["standard_game_id", "opponent_team_id", "opponent_pts"]]

    target_df = target_df.merge(
        opponent_scores,
        on="standard_game_id",
        how="left"
    )

    # Remove self-joins
    filtered_df = target_df[target_df["standard_team_id"] != target_df["opponent_team_id"]]

    if filtered_df.empty:
        logger.warning("After filtering, no valid rows remained. Returning original dataset.")
        return target_df

    # Calculate win/loss result
    filtered_df["win_loss_result"] = (filtered_df["pts"] > filtered_df["opponent_pts"]).astype(int)

    logger.debug(f"Win/loss result column added. Unique values: {filtered_df['win_loss_result'].unique()}")
    
    return filtered_df


def calculate_fantasy_points_playbyplayv2(playbyplay_df, column_mapping):
    """
    Calculates fantasy points for each player based on play-by-play actions.

    Args:
        playbyplay_df (pd.DataFrame): The play-by-play dataset.
        column_mapping (dict): Mapping for standardizing player IDs.

    Returns:
        pd.DataFrame: Processed DataFrame with cumulative fantasy points per player.
    """
    logger.info("Starting calculate fantasy points function")

    # **Standardize Player IDs & Convert to Integers**
    playbyplay_df = standardize_multiple_player_ids(playbyplay_df, column_mapping)

    for col in ["standard_player1_id", "standard_player2_id", "standard_player3_id"]:
        playbyplay_df[col] = pd.to_numeric(playbyplay_df[col], errors="coerce").fillna(0).astype(int)

    # **Fantasy Point Weights**
    fantasy_weights = {
        'points': 1.0,
        'fg3m_bonus': 0.5,
        'rebounds': 1.25,
        'assists': 1.5,
        'steals': 2.0,
        'blocks': 2.0,
        'turnovers': -0.5
    }

    # **Ensure Necessary Columns Exist**
    stat_categories = ["points", "rebounds", "assists", "steals", "blocks", "fg3m", "to", "fantasy_points", "cumulative_fantasy_points"]
    for stat in stat_categories:
        playbyplay_df[stat] = 0.0

    # === Combine Correct Description Columns ===
    playbyplay_df["description_text"] = (
        playbyplay_df["standard_home_description"].astype(str).fillna('') + " " +
        playbyplay_df["standard_visitor_description"].astype(str).fillna('')
    )

    # **Process Each Game Separately**
    all_game_outputs = []

    for game_id, game_df in playbyplay_df.groupby("standard_game_id"):
        logger.info(f"Processing fantasy points for game ID: {game_id}")

        # **Dictionary to Track Player Cumulative Fantasy Points for This Game**
        player_fantasy_totals = {}

        for idx, row in game_df.iterrows():
            player1_id = row["standard_player1_id"]
            player2_id = row["standard_player2_id"]
            player3_id = row["standard_player3_id"]
            description_text = row["description_text"]

            # **Ensure Players Are Tracked**
            for player_id in [player1_id, player2_id, player3_id]:
                if player_id > 0 and (game_id, player_id) not in player_fantasy_totals:
                    player_fantasy_totals[(game_id, player_id)] = 0.0

            # **Skip Missed Shots**
            if "MISS" in description_text:
                logger.debug(f"Row {idx}: Missed Shot Skipped - {description_text}")
                continue

            # **Initialize Fantasy Points for Current Row**
            row_fantasy_points = 0.0

            # **Track Points (Belong to player1_id)**
            if player1_id > 0 and "PTS" in description_text:
                points_scored = 2  # Default to 2 points
                if "3PT" in description_text:
                    points_scored += 1  # Extra point for 3PT
                    game_df.at[idx, "fg3m"] += 1
                    row_fantasy_points += fantasy_weights["fg3m_bonus"]

                elif "Free Throw" in description_text:
                    points_scored -= 1  # Free throw = 1 point

                game_df.at[idx, "points"] += points_scored
                row_fantasy_points += points_scored * fantasy_weights["points"]

            # **Track Rebounds (Belong to player1_id)**
            if player1_id > 0 and "REBOUND" in description_text:
                game_df.at[idx, "rebounds"] += 1
                row_fantasy_points += fantasy_weights["rebounds"]

            # **Track Turnovers (Belong to player1_id)**
            if player1_id > 0 and "Turnover" in description_text:
                game_df.at[idx, "to"] += 1
                row_fantasy_points += fantasy_weights["turnovers"]

            # **Track Assists (Belong to player2_id)**
            if player2_id > 0 and "AST" in description_text:
                game_df.at[idx, "assists"] += 1
                player_fantasy_totals[(game_id, player2_id)] += fantasy_weights["assists"]

            # **Track Steals (Belong to player2_id)**
            if player2_id > 0 and "STEAL" in description_text:
                game_df.at[idx, "steals"] += 1
                player_fantasy_totals[(game_id, player2_id)] += fantasy_weights["steals"]

            # **Track Blocks (Belong to player3_id)**
            if player3_id > 0 and "BLOCK" in description_text:
                game_df.at[idx, "blocks"] += 1
                player_fantasy_totals[(game_id, player3_id)] += fantasy_weights["blocks"]

            # **Update Player's Cumulative Fantasy Points**
            if player1_id > 0:
                player_fantasy_totals[(game_id, player1_id)] += row_fantasy_points
                game_df.at[idx, "fantasy_points"] = row_fantasy_points
                game_df.at[idx, "cumulative_fantasy_points"] = player_fantasy_totals[(game_id, player1_id)]

                # **Extra Debugging to Track Player's Fantasy Points Over Time**
                logger.debug(f"Row {idx}: Player {int(player1_id)} | Event {row['eventnum']} |"
                             f" Added {row_fantasy_points:.2f} FP |"
                             f" Cumulative FP Now: {player_fantasy_totals[(game_id, player1_id)]:.2f}")

        # **Store Processed Game Data**
        all_game_outputs.append(game_df)

    # **Concatenate All Processed Games into a Single DataFrame**
    final_output_df = pd.concat(all_game_outputs, ignore_index=True)

    # **Ensure fantasy points are correctly assigned to the final DataFrame**
    final_output_df["cumulative_fantasy_points"] = final_output_df.apply(
        lambda row: player_fantasy_totals.get((row["standard_game_id"], row["standard_player1_id"]), 0), axis=1
    )

    # **Log Sample Data After Processing**
    logger.info("Sample Data After Fantasy Points Calculation:")
    logger.info(final_output_df[["standard_game_id", "standard_player1_id", "eventnum", "fantasy_points", "cumulative_fantasy_points"]].head(10))

    return final_output_df


def calculate_team_relative_score_v2(row):
    """
    Calculates team-relative score for each play-by-play event.
    
    Args:
        row (pd.Series): A row from the play-by-play dataset.
    
    Returns:
        int: The team's relative score (positive if leading, negative if trailing).
    """
    # Ensure required columns exist
    if "standard_player1_team_id" not in row or "home_score" not in row or "away_score" not in row:
        return None  # Avoid errors if columns are missing

    # Determine if the team is home or away
    team_id = row["standard_player1_team_id"]
    home_score = row["home_score"]
    away_score = row["away_score"]

    # If team is home, calculate relative score
    if team_id == row["home_team_id"]:
        return home_score - away_score
    elif team_id == row["away_team_id"]:
        return away_score - home_score
    else:
        return None


def calculate_fantasy_points_playbyplayv3(playbyplay_df):
    """
    Calculates cumulative fantasy points for each player in the Play-by-Play V3 dataset.

    Args:
        playbyplay_df (pd.DataFrame): The play-by-play dataset.

    Returns:
        pd.DataFrame: Processed DataFrame with cumulative fantasy points per player.
    """
    logger.info("STARTING FANTASY POINTS CALCULATION FOR PLAY-BY-PLAY V3")

    # **Fantasy Point Weights**
    fantasy_weights = {
        'points': 1.0,
        'fg3m_bonus': 0.5,
        'rebounds': 1.25,
        'assists': 1.5,
        'steals': 2.0,
        'blocks': 2.0,
        'turnovers': -0.5
    }

    # **Ensure Necessary Columns Exist**
    playbyplay_df["fantasy_points"] = 0.0
    playbyplay_df["cumulative_fantasy_points"] = 0.0

    # **Dictionary to Track Player Cumulative Fantasy Points**
    player_fantasy_totals = {}

    # **Precompute Name-to-ID Mapping for Assist Matching**
    name_to_id_mapping = playbyplay_df.groupby("playername")["standard_player_id"].first().to_dict()

    # **Processing Events for Fantasy Points**
    for idx, row in playbyplay_df.iterrows():
        game_id = row["standard_game_id"]
        player_id = row["standard_player_id"]  # The main player involved in the action
        description_text = row["description"]

        # **Ensure Player is Tracked**
        if (game_id, player_id) not in player_fantasy_totals:
            player_fantasy_totals[(game_id, player_id)] = 0.0

        # **Skip Missed Shots**
        if "MISS" in description_text:
            logger.debug(f"Row {idx}: Missed Shot Skipped - {description_text}")
            continue

        # **Initialize Fantasy Points for Current Row**
        row_fantasy_points = 0.0

        # **Track Points (Belong to player_id)**
        if "PTS" in description_text:
            points_scored = 2  # Default to 2 points
            if "3PT" in description_text:
                points_scored += 1  # Extra point for 3PT
                row_fantasy_points += fantasy_weights["fg3m_bonus"]

            elif "Free Throw" in description_text:
                points_scored = 1  # Free throw = 1 point

            row_fantasy_points += points_scored * fantasy_weights["points"]

            logger.debug(f"Row {idx}: Player {player_id} scored {points_scored} points (+{row_fantasy_points} FP)")

        # **Track Rebounds**
        if "REBOUND" in description_text:
            row_fantasy_points += fantasy_weights["rebounds"]
            logger.debug(f"Row {idx}: Player {player_id} grabbed a rebound (+{fantasy_weights['rebounds']} FP)")

        # **Track Turnovers**
        if "Turnover" in description_text:
            row_fantasy_points += fantasy_weights["turnovers"]
            logger.debug(f"Row {idx}: Player {player_id} committed a turnover (-{abs(fantasy_weights['turnovers'])} FP)")

        # **Track Assists (Belong to another player)**
        match_ast = re.search(r"\(([\w\s.-]+) (\d+) AST\)", description_text)
        if match_ast:
            assist_player_name = match_ast.group(1)  # Extract assist player name
            assist_id = name_to_id_mapping.get(assist_player_name, None)  # Use precomputed mapping

            if assist_id:
                if (game_id, assist_id) not in player_fantasy_totals:
                    player_fantasy_totals[(game_id, assist_id)] = 0.0
                player_fantasy_totals[(game_id, assist_id)] += fantasy_weights["assists"]

                logger.debug(f"Row {idx}: Player {assist_id} assisted (+{fantasy_weights['assists']} FP)")

        # **Track Steals**
        if "STEAL" in description_text:
            row_fantasy_points += fantasy_weights["steals"]
            logger.debug(f"Row {idx}: Player {player_id} got a steal (+{fantasy_weights['steals']} FP)")

        # **Track Blocks**
        if "BLOCK" in description_text:
            row_fantasy_points += fantasy_weights["blocks"]
            logger.debug(f"Row {idx}: Player {player_id} blocked a shot (+{fantasy_weights['blocks']} FP)")

        # **Update Player's Cumulative Fantasy Points**
        player_fantasy_totals[(game_id, player_id)] += row_fantasy_points
        playbyplay_df.at[idx, "fantasy_points"] = row_fantasy_points
        playbyplay_df.at[idx, "cumulative_fantasy_points"] = player_fantasy_totals[(game_id, player_id)]

        # **Extra Debugging to Track Player's Fantasy Points Over Time**
        logger.debug(f"Row {idx}: Player {player_id} | Event {row['eventnum']} |"
                     f" Added {row_fantasy_points:.2f} FP |"
                     f" Cumulative FP Now: {player_fantasy_totals[(game_id, player_id)]:.2f}")

    # **Log Sample Data After Processing**
    logger.info("Sample Data After Fantasy Points Calculation:")
    logger.info(playbyplay_df[["standard_game_id", "standard_player_id", "eventnum", "fantasy_points", "cumulative_fantasy_points"]].head(20))

    return playbyplay_df


def calculate_team_relative_score_v3(row):
    """
    Calculates team-relative score for each play-by-play event.
    
    Args:
        row (pd.Series): A row from the play-by-play dataset.
    
    Returns:
        int: The team's relative score (positive if leading, negative if trailing).
    """
    # Ensure required columns exist
    if "standard_team_id" not in row or "home_score" not in row or "away_score" not in row:
        return None  # Avoid errors if columns are missing

    # Determine if the team is home or away
    team_id = row["standard_team_id"]
    home_score = row["home_score"]
    away_score = row["away_score"]

    # If team is home, calculate relative score
    if row["play_home_or_away_team"] == "h":  # Home team
        return home_score - away_score
    elif row["play_home_or_away_team"] == "v":  # Away team
        return away_score - home_score
    else:
        return None  # Handle cases where location isn't defined


'''def calculate_playmaker_fantasy_pts(dataset_df, **kwargs):
    """
    Calculates playmaker_fantasy_pts for each row in the playerdashboardbyshootingsplits_assistedby dataset.

    Args:
        dataset_df (pd.DataFrame): DataFrame containing assisted field goals per playmaker and fantasy points.
        **kwargs: Additional arguments (e.g., timeout) to allow compatibility with generic fetch logic.

    Returns:
        pd.DataFrame: Updated DataFrame with playmaker_fantasy_pts as the target variable.
    """

    logger.info("🔹 Calculating playmaker_fantasy_pts...")
    logger.debug(f"Columns available before transformation: {dataset_df.columns.tolist()}")

    # Ensure required columns exist
    required_columns = ["standard_player_id", "fgm", "nba_fantasy_pts"]
    if not all(col in dataset_df.columns for col in required_columns):
        logger.error(f"❌ Missing required columns in dataset_df: {required_columns}")
        return dataset_df

    # Compute total FGM across all players
    total_fgm_across_all = dataset_df["fgm"].sum()
    if total_fgm_across_all == 0:
        logger.warning("⚠️ Total Assisted FGM is 0. Avoiding division by zero.")
        dataset_df["playmaker_fantasy_pts"] = 0
        return dataset_df

    logger.info(f"📊 Total Assisted FGM Across All Players: {total_fgm_across_all:.2f}")

    # Calculate playmaker fantasy points
    dataset_df["playmaker_fantasy_pts"] = (
        (dataset_df["fgm"] / total_fgm_across_all) * dataset_df["nba_fantasy_pts"]
    )
    dataset_df["playmaker_fantasy_pts"].fillna(0, inplace=True)

    logger.info(f"✅ Successfully processed {len(dataset_df)} rows with playmaker_fantasy_pts.")
    return dataset_df'''


def calculate_player_points(dataset_df, main_dataset_key, player_ids=None, season=None, timeout=60):
    """
    Fetches per-player general splits and calculates player points.
    Depending on `main_dataset_key`, applies one of several custom logic paths:
    - Scaled points per game
    - Assisted shot distribution
    - Shot distance weighting
    - Shot type distribution
    """
    from nba_ml.core.general_model import DATASET_CONFIGS_2

    logger.info(f"📊 Calculating player point targets for: {main_dataset_key}")

    # === Fetch general splits one-by-one ===
    general_stats = []
    for pid in player_ids or []:
        try:
            df = fetch_dataset(
                endpoint_class=PlayerDashboardByGeneralSplits,
                dataset_index=0,
                player_id=pid,
                season=season,
                timeout=timeout
            )
            if df is not None and not df.empty:
                df["standard_player_id"] = str(pid)
                general_stats.append(df)
        except Exception as e:
            logger.warning(f"⚠️ Failed to fetch general splits for player {pid}: {e}")

    if not general_stats:
        logger.warning("⚠️ No general splits data fetched for any player.")
        return dataset_df

    support_df = pd.concat(general_stats, ignore_index=True)

    # Standardize and clean columns
    support_df.columns = (
        support_df.columns.str.strip()
                          .str.replace(r"[^\x00-\x7F]+", "", regex=True)
                          .str.lower()
    )
    if "player_id" in support_df.columns:
        support_df.rename(columns={"player_id": "standard_player_id"}, inplace=True)

    # Apply column mappings from config
    col_map = DATASET_CONFIGS_2.get("playerdashboardbygeneralsplits_overall", {}).get("column_mappings", {})
    for std_col, raw_cols in col_map.items():
        for raw_col in raw_cols:
            if raw_col in support_df.columns:
                support_df[std_col] = support_df[raw_col]
                break

    # Ensure merge keys are strings
    dataset_df["standard_player_id"] = dataset_df["standard_player_id"].astype(str)
    support_df["standard_player_id"] = support_df["standard_player_id"].astype(str)

    # Safe subset and merge
    required_cols = ["standard_player_id", "pts", "ftm", "gp"]
    if not all(col in support_df.columns for col in required_cols):
        logger.error(f"❌ Required columns missing from support_df: {required_cols}")
        return dataset_df

    try:
        merged_df = dataset_df.merge(
            support_df[required_cols].copy(),
            on="standard_player_id",
            how="left"
        )
    except Exception as e:
        logger.error(f"❌ Merge failed: {e}")
        return dataset_df

    # Handle possible duplicated columns
    if "gp_y" in merged_df.columns:
        merged_df.rename(columns={"gp_y": "gp"}, inplace=True)
    if "gp_x" in merged_df.columns:
        merged_df.drop(columns=["gp_x"], inplace=True)

    # Final check and computation
    if merged_df[["pts", "ftm", "gp"]].isnull().all(axis=None):
        logger.warning("⚠️ All target inputs are null after merge. Skipping.")
        return dataset_df

    merged_df["player_points"] = merged_df["pts"] - merged_df["ftm"]

    # Apply different logic depending on dataset type
    if main_dataset_key == "playerdashboardbyshootingsplits_overall":
        logger.info("🔹 Scaling player points per game.")
        merged_df["player_points"] = merged_df.apply(
            lambda row: row["player_points"] / row["gp"] if row["gp"] > 0 else 0,
            axis=1
        )

    elif main_dataset_key in ("playerdashboardbyshootingsplits_assistedshot", "playerdashboardbyshootingsplits_assistedby"):
        logger.info(f"🔹 Applying assisted shot logic for {main_dataset_key}")
        total_fg_col = "total_fg_points" if "assistedshot" in main_dataset_key else "total_assisted_fg_points"

        total_fg_points = merged_df.groupby("standard_player_id").apply(
            lambda x: (((x["fgm"] - x["fg3m"]) * 2) + x["fg3m"] * 3).sum()
        ).rename(total_fg_col)

        merged_df = merged_df.merge(total_fg_points, on="standard_player_id", how="left")

        merged_df["adjusted_player_points"] = merged_df.apply(
            lambda row: (
                ((((row["fgm"] - row["fg3m"]) * 2) + row["fg3m"] * 3) / row[total_fg_col]) *
                (row["player_points"] / row["gp"])
            ) if row.get(total_fg_col, 0) > 0 and row.get("gp", 0) > 0 else 0,
            axis=1
        )

    elif main_dataset_key in ("playerdashboardbyshootingsplits_shot5ft", "playerdashboardbyshootingsplits_shot8ft"):
        logger.info("🔹 Applying shot distance weighted logic.")
        total_fg_points = merged_df.groupby("standard_player_id").apply(
            lambda x: (((x["fgm"] - x["fg3m"]) * 2) + x["fg3m"] * 3).sum()
        ).rename("total_fg_points")

        merged_df = merged_df.merge(total_fg_points, on="standard_player_id", how="left")

        merged_df["shot_weight"] = merged_df["fga"] * merged_df["fg_pct"]
        total_weight = merged_df.groupby("standard_player_id")["shot_weight"].transform("sum")
        merged_df["shot_weight"] = merged_df["shot_weight"] / total_weight

        merged_df["distance_weighted_points"] = merged_df.apply(
            lambda row: row["shot_weight"] * (row["player_points"] / row["gp"])
            if row.get("gp", 0) > 0 else 0,
            axis=1
        )

    elif main_dataset_key in ("playerdashboardbyshootingsplits_shottype", "playerdashboardbyshootingsplits_shottypesummary", "playerdashboardbyshootingsplits_shotarea"):
        logger.info("🔹 Applying shot type logic.")
        total_fg_points = merged_df.groupby("standard_player_id").apply(
            lambda x: (((x["fgm"] - x["fg3m"]) * 2) + x["fg3m"] * 3).sum()
        ).rename("total_fg_points")

        merged_df = merged_df.merge(total_fg_points, on="standard_player_id", how="left")

        merged_df["shot_type_weighted_points"] = merged_df.apply(
            lambda row: (
                (((row["fgm"] - row["fg3m"]) * 2) + row["fg3m"] * 3) / row["total_fg_points"] *
                (row["player_points"] / row["gp"])
            ) if row.get("total_fg_points", 0) > 0 and row.get("gp", 0) > 0 else 0,
            axis=1
        )

    return merged_df



def calculate_team_contribution_scores(dataset_df, target_df, main_dataset_key):
    """
    Merges target_df into dataset_df and applies dataset-specific team assist or contribution score calculations.

    Args:
        dataset_df (pd.DataFrame): The main dataset (e.g., assisted shot breakdowns).
        target_df (pd.DataFrame): The team-level target dataset with points/wins/stats.
        main_dataset_key (str): The key that indicates dataset type (used for conditional logic).

    Returns:
        pd.DataFrame: The updated dataset_df with calculated contribution scores.
    """
    logger.info(f"Merging team dataset for key: {main_dataset_key}")

    if dataset_df.empty or target_df.empty:
        logger.warning("Cannot apply team contribution transformation: empty dataset(s).")
        return dataset_df

    if main_dataset_key in ("teamdashboardbyshootingsplits_assistedby", "teamdashboardbyshootingsplits_assistedshot"
                            "teamdashboardbyshootingsplits_overall", "teamdashboardbyshootingsplits_shot5ft"):
        # Check necessary columns
        required_cols = ["fgm", "fg3m", "standard_team_id"]
        if not all(col in dataset_df.columns for col in required_cols):
            logger.warning("Missing required columns in dataset_df.")
            return dataset_df
        if "pts" not in target_df.columns or "w" not in target_df.columns or "l" not in target_df.columns:
            logger.warning("Missing required columns in target_df.")
            return dataset_df

        # Merge team-level total points and win percentage into dataset_df
        merged_df = dataset_df.merge(
            target_df[["standard_team_id", "pts", "w", "l"]],
            on="standard_team_id",
            how="left"
        )

        # Calculate total FG points per team
        team_fg_points = merged_df.groupby("standard_team_id").apply(
            lambda x: (((x["fgm"] - x["fg3m"]) * 2) + (x["fg3m"] * 3)).sum()
        ).rename("total_team_fg_points")

        merged_df = merged_df.merge(team_fg_points, on="standard_team_id", how="left")

        # Calculate team win percentage
        merged_df["team_win_pct"] = merged_df.apply(
            lambda row: row["w"] / (row["w"] + row["l"]) if (row["w"] + row["l"]) > 0 else 0,
            axis=1
        )

        # Define target variable keys to calculate using the same formula
        contribution_targets = [
            "w_pct_assist_contribution",
            "w_pct_shot_distance",
            "w_pct_shot_area",
            "w_pct_shot_type"
        ]

        # Apply the same calculation across all target variable columns
        for target_col in contribution_targets:
            merged_df[target_col] = merged_df.apply(
                lambda row: (
                    ((((row["fgm"] - row["fg3m"]) * 2) + (row["fg3m"] * 3)) / row["total_team_fg_points"]) *
                    row["team_win_pct"]
                ) if row["total_team_fg_points"] > 0 else 0,
                axis=1
            )

        logger.info("w_pct_assist_contribution calculated successfully.")
        return merged_df

    # Add more elif blocks here for other team dataset keys (e.g., 'teamdashboardbyshootingsplits_overall')

    logger.warning(f"No transformation rule defined for dataset key: {main_dataset_key}")
    return dataset_df


def calculate_teamdashptreb_target_variable(dataset_df, target_df, main_dataset_key):
    # Merge win percentage into the dataset
    merged = dataset_df.merge(
        target_df[["standard_team_id", "standard_season", "w_pct"]],
        on=["standard_team_id", "standard_season"],
        how="left"
    )

    # Add win-weighted rebounding frequency
    merged["reb_impact_score"] = merged["reb_frequency"] * merged["w_pct"]

    return merged


def calculate_teamdashptshots_target_variable(dataset_df, target_df, main_dataset_key):
    # Merge win percentage from general splits into the dataset
    merged = dataset_df.merge(
        target_df[["standard_team_id", "standard_season", "w_pct"]],
        on=["standard_team_id", "standard_season"],
        how="left"
    )

    # Calculate weighted spacing efficiency target
    merged["shots_impact_score"] = (
        merged["efg_pct"] * merged["fga_frequency"] * merged["w_pct"]
    )

    return merged


def build_team_to_players_map(season: Union[str, List[str]], team_ids: list) -> dict:
    team_to_players = {}

    # Ensure season is a string
    if isinstance(season, list):
        season = season[0] if season else None

    try:
        df = fetch_dataset(LeagueDashPlayerStats, dataset_index=0, season=season, timeout=60)
        if df is None or df.empty:
            logger.warning(f"⚠️ LeagueDashPlayerStats returned empty for season {season}")
            return {tid: [] for tid in team_ids}

        df["TEAM_ID"] = df["TEAM_ID"].astype(int)
        df["PLAYER_ID"] = df["PLAYER_ID"].astype(int)

        for team_id in team_ids:
            team_df = df[df["TEAM_ID"] == team_id]
            team_to_players[team_id] = team_df["PLAYER_ID"].tolist()

    except Exception as e:
        logger.warning(f"⚠️ Failed to build team-to-players map using LeagueDashPlayerStats: {e}")
        team_to_players = {tid: [] for tid in team_ids}

    return team_to_players


def build_game_to_players_map(season: str, valid_game_ids: list) -> dict:
    """
    Returns {game_id: set(player_id)} for a given season.
    Requires playergamelogs_gamelogs to be preloaded or fetched.
    """
    from nba_api_fetch import fetch_dataset
    from nba_api.stats.endpoints import PlayerGameLogs

    df = fetch_dataset(PlayerGameLogs, dataset_index=0, season_nullable=season, timeout=60)
    df = df[df["GAME_ID"].isin(valid_game_ids)]
    
    return df.groupby("GAME_ID")["PLAYER_ID"].apply(set).to_dict()


def parallel_fetch_combinations(dataset_key, dataset_config, param_combinations, param_keys_with_lists, season):
    def fetch_combination(combination):
        try:
            # Optional: jitter to avoid API burst rate limiting
            time.sleep(random.uniform(0.1, 0.5))  

            fetch_params = dataset_config.get("fetch_params", {}).copy()
            for i, key in enumerate(param_keys_with_lists):
                fetch_params[key] = combination[i]

            dataset_callable, dataset_index, required_params = ENDPOINTS_MAP[dataset_key]
            fetch_params["dataset_index"] = dataset_index
            if season and dataset_key != "playergamelogs_gamelogs":
                fetch_params["season"] = season
            else:
                if season:
                    logger.debug(f"🔧 Skipping re-adding 'season' to fetch_params for {dataset_key} to avoid API error.")

            if "game_ids" in required_params and isinstance(fetch_params.get("game_ids"), str):
                fetch_params["game_ids"] = [fetch_params["game_ids"]]

            if dataset_key.startswith("shotchartdetail") and "season" in fetch_params:
                del fetch_params["season"]

            logger.debug(f"🛠️ Calling fetch_dataset with:\n{json.dumps(fetch_params, indent=2, default=str)}")
            df = fetch_dataset(dataset_callable, **fetch_params)
            return df if df is not None and not df.empty else None
        except Exception as e:
            logger.error(f"❌ Error fetching combination {combination}: {e}")
            return None

    # === Dynamic worker pool size ===
    DEFAULT_MAX_WORKERS = 6

    SAFE_MAX = min(12, os.cpu_count() * 2)
    MAX_WORKERS = int(os.getenv("NBA_API_MAX_WORKERS", DEFAULT_MAX_WORKERS))
    MAX_WORKERS = min(MAX_WORKERS, SAFE_MAX)

    logger.info(f"🚦 Using ThreadPoolExecutor with max_workers={MAX_WORKERS}")

    fetched_dataframes = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(fetch_combination, combo): combo for combo in param_combinations}
        for future in as_completed(futures):
            result = future.result()
            if result is not None:
                fetched_dataframes.append(result)

    return fetched_dataframes

    # EXAMPLE RUN - set NBA_API_MAX_WORKERS=10 && python general_model.py


def inject_gp_and_min_from_gamesplits(df: pd.DataFrame, dataset_key: str, fetch_params: dict) -> pd.DataFrame:
    """
    Injects 'gp' and 'min' columns into the provided dataframe using playerdashboardbygamesplits_overall.
    Assumes standard_player_id is already present in df.
    """
    from nba_ml.core.general_model import DATASET_CONFIGS_2

    logger.info(f"🔗 Attempting GP/MIN injection for dataset: {dataset_key}")

    try:
        # === Fetch gamesplits
        gamesplits_key = "playerdashboardbygamesplits_overall"
        gamesplits_config = DATASET_CONFIGS_2[gamesplits_key]

        gamesplits_df = fetch_dataset(
            ENDPOINTS_MAP[gamesplits_key][0],
            player_id=fetch_params.get("player_id"),
            season=fetch_params.get("season"),
            dataset_index=ENDPOINTS_MAP[gamesplits_key][1]
        )

        # Inject player ID if missing
        if "standard_player_id" not in gamesplits_df.columns:
            gamesplits_df = inject_standard_player_id_column(gamesplits_df, dataset_key=gamesplits_key, **fetch_params)

        # Standardize columns
        gamesplits_df = standardize_column_mappings(gamesplits_df, gamesplits_config["column_mappings"])

        # Keep only relevant merge columns
        gamesplits_df = gamesplits_df[["standard_player_id", "gp", "min"]]

        # Merge into main df
        df = df.merge(gamesplits_df, on="standard_player_id", how="left")
        logger.info(f"✅ Successfully injected GP/MIN for {dataset_key}")

    except Exception as e:
        logger.warning(f"⚠️ Failed GP/MIN injection for {dataset_key}: {e}")

    return df


def inject_gp_and_min_from_leaguedashplayerstats(df: pd.DataFrame, dataset_key: str, fetch_params: dict) -> pd.DataFrame:
    """
    Injects 'gp' and 'min' into df using league-wide season data from leaguedashplayerstats_playerstats.
    Assumes both datasets are season-wide and use only 'season' as fetch param.

    Args:
        df (pd.DataFrame): Target dataset needing gp/min.
        dataset_key (str): Dataset being processed (e.g. shot locations).
        fetch_params (dict): Parameters for fetching source data, must include 'season'.

    Returns:
        pd.DataFrame: df with 'gp' and 'min' columns injected from leaguedashplayerstats.
    """
    try:
        source_key = "leaguedashplayerstats_playerstats"
        source_callable, source_index, _ = ENDPOINTS_MAP[source_key]

        season = fetch_params.get("season")
        if not season:
            logger.warning("⚠️ Cannot inject gp/min: 'season' missing from fetch_params.")
            return df

        source_params = {
            "season": season,
            "dataset_index": source_index,
        }

        logger.info(f"🔁 Fetching full {source_key} dataset for gp/min injection...")
        source_df = fetch_dataset(source_callable, **source_params)

        if source_df is None or source_df.empty:
            logger.warning("⚠️ Source df is empty — skipping gp/min injection.")
            return df

        # Standardize column names
        source_df.columns = source_df.columns.str.lower()
        source_df.rename(columns={
            "player_id": "standard_player_id",
        }, inplace=True)

        # Merge in gp/min
        if "standard_player_id" in df.columns:
            df = df.merge(
                source_df[["standard_player_id", "gp", "min"]],
                on="standard_player_id",
                how="left"
            )
            logger.info(f"✅ Injected 'gp' and 'min' into {dataset_key} from {source_key}.")
        else:
            logger.warning("⚠️ Cannot inject gp/min: 'standard_player_id' missing from target df.")

    except Exception as e:
        logger.exception(f"❌ Exception during gp/min injection for {dataset_key}")

    return df




from nba_api.stats.endpoints import BoxScoreTraditionalV2

def calculate_draftkings_fp(row, divide_by_gp=False):
    try:
        pts = row.get("pts", 0)
        reb = row.get("reb", 0)
        ast = row.get("ast", 0)
        stl = row.get("stl", 0)
        blk = row.get("blk", 0)
        tov = row.get("to", row.get("tov", 0))
        fg3m = row.get("fg3m", 0)
        gp = row.get("gp", 1)

        base_fp = (
            pts * 1.0 +
            reb * 1.25 +
            ast * 1.5 +
            stl * 2.0 +
            blk * 2.0 +
            fg3m * 0.5 +
            tov * -0.5
        )

        double_double_count = sum([
            int(pts >= 10),
            int(reb >= 10),
            int(ast >= 10),
            int(stl >= 10),
            int(blk >= 10)
        ])
        bonus = 3.0 if double_double_count >= 3 else 1.5 if double_double_count == 2 else 0.0

        total_fp = base_fp + bonus
        return total_fp / gp if divide_by_gp and gp > 0 else total_fp

    except Exception as e:
        logger.warning(f"❌ DraftKings FP error: {e}")
        return None
    

def fetch_and_calculate_dk_fp_from_infographic(dataset_df, timeout=60) -> pd.DataFrame:
    """
    Fetch InfographicFanDuelPlayer for each game and calculate DraftKings FP.

    Args:
        dataset_df (pd.DataFrame): The original feature dataset containing game IDs.
        timeout (int): Timeout in seconds for the API fetch.

    Returns:
        pd.DataFrame: A DataFrame with columns ['standard_player_id', 'standard_game_id', 'standard_season', 'nba_fantasy_pts']
    """
    from nba_api.stats.endpoints import InfographicFanDuelPlayer

    if "standard_game_id" not in dataset_df.columns:
        logger.error("❌ 'standard_game_id' not found in dataset_df. Cannot fetch infographic.")
        return pd.DataFrame()

    game_ids = dataset_df["standard_game_id"].dropna().unique().tolist()
    if not game_ids:
        logger.warning("⚠️ No valid game_ids found in dataset_df.")
        return pd.DataFrame()

    all_dfs = []

    for gid in game_ids:
        try:
            logger.info(f"📦 Fetching InfographicFanDuelPlayer for game_id={gid}")
            df = fetch_dataset(
                InfographicFanDuelPlayer,
                dataset_index=0,
                game_id=gid,
                timeout=timeout
            )

            if df is None or df.empty:
                logger.warning(f"⚠️ No data for game_id={gid}")
                continue

            df.columns = df.columns.str.lower()
            df["gp"] = 1

            # Patch missing stat columns
            for col in ["pts", "reb", "ast", "stl", "blk", "fg3m"]:
                if col not in df.columns:
                    df[col] = 0

            # Standardize IDs
            df["standard_player_id"] = df.get("player_id", "")
            df["standard_team_id"] = df.get("team_id", "") 
            df["standard_game_id"] = df.get("game_id", gid)
            df["standard_season"] = df.get("season_id", None)

            # Ensure merge key types are strings
            df["standard_player_id"] = df["standard_player_id"].astype(str)
            df["standard_team_id"] = df["standard_team_id"].astype(str) 
            df["standard_game_id"] = df["standard_game_id"].astype(str)

            # Log sample of merge key values and types
            logger.debug(f"🧪 Sample player_ids: {df['standard_player_id'].head(3).tolist()}")
            logger.debug(f"🧪 Sample game_ids: {df['standard_game_id'].head(3).tolist()}")
            logger.debug(f"🧪 Dtypes — player_id: {df['standard_player_id'].dtype}, game_id: {df['standard_game_id'].dtype}")

            # Calculate DK fantasy points
            df["nba_fantasy_pts"] = df.apply(
                lambda row: calculate_draftkings_fp(row, divide_by_gp=False),
                axis=1
            ).astype("float32")

            '''if "min" in df.columns:
                df = df[df["min"].fillna(0) > 0]

            # After calculating nba_fantasy_pts
            df = df[df["nba_fantasy_pts"].notna()]'''

            # Output only necessary columns
            output_cols = [
                "standard_player_id", "standard_team_id", "standard_game_id", "standard_season", "nba_fantasy_pts"
            ]
            df_final = df[[col for col in output_cols if col in df.columns]]

            all_dfs.append(df_final)

        except Exception as e:
            logger.error(f"❌ Error fetching or processing game_id={gid}: {e}")

    if not all_dfs:
        return pd.DataFrame()

    return pd.concat(all_dfs, ignore_index=True)


'''def fetch_and_calculate_dk_fp_boxscore(game_id: str, timeout: int = 60) -> pd.DataFrame:
    """
    Fetches BoxScoreTraditionalV2 for a single game and calculates DraftKings fantasy points for each player.

    Returns:
        DataFrame with columns: player_id, game_id, dk_fantasy_pts
    """
    try:
        logger.info(f"📦 Fetching BoxScoreTraditionalV2 for game_id={game_id} to calculate DK FP")
        df = fetch_dataset(BoxScoreTraditionalV2, dataset_index=0, game_id=game_id, timeout=timeout)
        if df.empty:
            logger.warning(f"⚠️ No BoxScoreTraditionalV2 data found for game_id={game_id}")
            return pd.DataFrame()

        df.columns = df.columns.str.lower()
        df["gp"] = 1  # for consistency with calculate_draftkings_fp
        df["dk_fantasy_pts"] = df.apply(lambda row: calculate_draftkings_fp(row), axis=1)
        df["game_id"] = game_id  # ensure game_id is present for merging

        return df[["player_id", "game_id", "dk_fantasy_pts"]]

    except Exception as e:
        logger.error(f"❌ Error fetching or calculating DK FP for game_id={game_id}: {e}")
        return pd.DataFrame()'''


from nba_api.stats.endpoints import PlayerCareerStats

def fetch_and_calculate_dk_fp_season_avg_regularseason(timeout: int = 60) -> pd.DataFrame:
    """
    Fetches PlayerCareerStats regular season totals and calculates DK FP per game averages.
    """
    try:
        logger.info("📦 Fetching PlayerCareerStats (Regular Season) to calculate DK FP season averages.")

        df = fetch_dataset(
            PlayerCareerStats,
            dataset_index=0,  # Regular season totals
            timeout=timeout
        )

        if df.empty:
            logger.warning("⚠️ No PlayerCareerStats regular season data fetched.")
            return pd.DataFrame()

        df.columns = df.columns.str.lower()

        # Ensure 'gp' is numeric and non-null
        df["gp"] = pd.to_numeric(df.get("gp", 0), errors="coerce").fillna(0)

        # Calculate DK FP averages
        df["dk_fantasy_pts_avg"] = df.apply(
            lambda row: calculate_draftkings_fp(row, divide_by_gp=True),
            axis=1
        )

        logger.info(f"✅ Calculated DK FP season averages for {len(df)} player-season rows.")
        return df[["standard_player_id", "standard_season", "dk_fantasy_pts_avg", "gp"]]

    except Exception as e:
        logger.error(f"❌ Error fetching/calc DK FP season avg (Regular Season): {e}")
        return pd.DataFrame()


def fetch_and_calculate_dk_fp_season_avg_postseason(timeout: int = 60) -> pd.DataFrame:
    """
    Fetches PlayerCareerStats postseason totals and calculates DK FP per game averages.
    """
    try:
        logger.info("📦 Fetching PlayerCareerStats (Postseason) to calculate DK FP season averages.")

        df = fetch_dataset(
            PlayerCareerStats,
            dataset_index=2,  # Postseason totals
            timeout=timeout
        )

        if df.empty:
            logger.warning("⚠️ No PlayerCareerStats postseason data fetched.")
            return pd.DataFrame()

        df.columns = df.columns.str.lower()

        # Ensure 'gp' is numeric and non-null
        df["gp"] = pd.to_numeric(df.get("gp", 0), errors="coerce").fillna(0)

        # Calculate DK FP averages
        df["dk_fantasy_pts_avg"] = df.apply(
            lambda row: calculate_draftkings_fp(row, divide_by_gp=True),
            axis=1
        )

        logger.info(f"✅ Calculated DK FP postseason averages for {len(df)} player-season rows.")
        return df[["standard_player_id", "standard_season", "dk_fantasy_pts_avg", "gp"]]

    except Exception as e:
        logger.error(f"❌ Error fetching/calc DK FP season avg (Postseason): {e}")
        return pd.DataFrame()


def fetch_and_calculate_dk_fp_season_avg_combined(timeout: int = 60) -> pd.DataFrame:
    """
    Fetches PlayerCareerStats for regular season and postseason, combines, and calculates DK FP per game averages.
    """
    try:
        logger.info("📦 Fetching PlayerCareerStats (Regular + Postseason) to calculate combined DK FP season averages.")

        df_regular = fetch_and_calculate_dk_fp_season_avg_regularseason(timeout=timeout)
        df_post = fetch_and_calculate_dk_fp_season_avg_postseason(timeout=timeout)

        if df_regular.empty and df_post.empty:
            logger.warning("⚠️ No PlayerCareerStats data available for combined DK FP calc.")
            return pd.DataFrame()
        elif df_regular.empty:
            combined_df = df_post.copy()
        elif df_post.empty:
            combined_df = df_regular.copy()
        else:
            combined_df = pd.concat([df_regular, df_post], ignore_index=True)

        # Calculate total DK FP by multiplying avg * gp
        combined_df["total_dk_fp"] = combined_df["dk_fantasy_pts_avg"] * combined_df["gp"]

        # Group and sum total DK FP and GP
        combined_df = combined_df.groupby(["standard_player_id", "standard_season"]).agg({
            "total_dk_fp": "sum",
            "gp": "sum"
        }).reset_index()

        # Compute final per-game DK FP average
        combined_df["dk_fantasy_pts_avg"] = combined_df.apply(
            lambda row: 0 if row["gp"] == 0 else row["total_dk_fp"] / row["gp"],
            axis=1
        )

        # Reorder columns for clarity
        combined_df = combined_df[["standard_player_id", "standard_season", "dk_fantasy_pts_avg", "gp"]]

        logger.info(f"✅ Combined DK FP season averages calculated for {len(combined_df)} player-season rows.")
        return combined_df

    except Exception as e:
        logger.error(f"❌ Error fetching/calc DK FP season avg (Combined): {e}")
        return pd.DataFrame()
    

def fetch_and_calculate_dk_fp_career_avg_regularseason(timeout: int = 60) -> pd.DataFrame:
    """
    Fetches PlayerCareerStats career totals for regular season and calculates DK FP per game averages.
    """
    try:
        logger.info("📦 Fetching PlayerCareerStats (Career Regular Season) to calculate DK FP career averages.")

        df = fetch_dataset(
            PlayerCareerStats,
            dataset_index=1,  # Career totals regular season
            timeout=timeout
        )

        if df.empty:
            logger.warning("⚠️ No PlayerCareerStats career regular season data fetched.")
            return pd.DataFrame()

        df.columns = df.columns.str.lower()

        # Defensive guard to ensure 'gp' present and numeric
        df["gp"] = pd.to_numeric(df.get("gp", 0), errors="coerce").fillna(0).astype(int)

        # Compute total DK FP across career, then average per game
        df["total_dk_fp"] = df.apply(lambda row: calculate_draftkings_fp(row, divide_by_gp=False), axis=1)
        df["dk_fantasy_pts_avg"] = df.apply(
            lambda row: 0 if row["gp"] == 0 else row["total_dk_fp"] / row["gp"],
            axis=1
        )

        out_df = df[["standard_player_id", "dk_fantasy_pts_avg", "gp"]].copy()
        logger.info(f"✅ DK FP career averages (regular season) calculated for {len(out_df)} players.")
        return out_df

    except Exception as e:
        logger.error(f"❌ Error fetching/calc DK FP career avg (Regular Season): {e}")
        return pd.DataFrame()


def fetch_and_calculate_dk_fp_career_avg_postseason(timeout: int = 60) -> pd.DataFrame:
    """
    Fetches PlayerCareerStats career totals for postseason and calculates DK FP per game averages.
    """
    try:
        logger.info("📦 Fetching PlayerCareerStats (Career Postseason) to calculate DK FP career averages.")

        df = fetch_dataset(
            PlayerCareerStats,
            dataset_index=3,  # Career totals postseason
            timeout=timeout
        )

        if df.empty:
            logger.warning("⚠️ No PlayerCareerStats career postseason data fetched.")
            return pd.DataFrame()

        df.columns = df.columns.str.lower()

        # Defensive guard to ensure 'gp' present and numeric
        df["gp"] = pd.to_numeric(df.get("gp", 0), errors="coerce").fillna(0).astype(int)

        # Compute total DK FP across career, then average per game
        df["total_dk_fp"] = df.apply(lambda row: calculate_draftkings_fp(row, divide_by_gp=False), axis=1)
        df["dk_fantasy_pts_avg"] = df.apply(
            lambda row: 0 if row["gp"] == 0 else row["total_dk_fp"] / row["gp"],
            axis=1
        )

        out_df = df[["standard_player_id", "dk_fantasy_pts_avg", "gp"]].copy()
        logger.info(f"✅ DK FP career averages (postseason) calculated for {len(out_df)} players.")
        return out_df

    except Exception as e:
        logger.error(f"❌ Error fetching/calc DK FP career avg (Postseason): {e}")
        return pd.DataFrame()


def fetch_and_calculate_dk_fp_career_avg_combined(timeout: int = 60) -> pd.DataFrame:
    """
    Fetches PlayerCareerStats career totals for regular season and postseason,
    combines, and calculates DK FP per game career averages.
    """
    try:
        logger.info("📦 Fetching PlayerCareerStats (Career Regular + Postseason) to calculate combined DK FP career averages.")

        df_regular = fetch_and_calculate_dk_fp_career_avg_regularseason(timeout=timeout)
        df_post = fetch_and_calculate_dk_fp_career_avg_postseason(timeout=timeout)

        if df_regular.empty and df_post.empty:
            logger.warning("⚠️ No PlayerCareerStats career data available for combined DK FP calculation.")
            return pd.DataFrame()
        elif df_regular.empty:
            combined_df = df_post.copy()
        elif df_post.empty:
            combined_df = df_regular.copy()
        else:
            combined_df = pd.concat([df_regular, df_post], ignore_index=True)

        # Group by player_id: sum total DK FP across all games, sum GP, then compute per-game DK FP
        combined_df = combined_df.groupby("standard_player_id").agg({
            "dk_fantasy_pts_avg": lambda x: (x * combined_df.loc[x.index, "gp"]).sum(),
            "gp": "sum"
        }).reset_index()

        # Calculate true per-game career average
        combined_df["dk_fantasy_pts_avg"] = combined_df.apply(
            lambda row: 0 if row["gp"] == 0 else row["dk_fantasy_pts_avg"] / row["gp"],
            axis=1
        )

        combined_df = combined_df[["standard_player_id", "dk_fantasy_pts_avg", "gp"]].copy()

        logger.info(f"✅ Combined DK FP career averages calculated for {len(combined_df)} players.")
        return combined_df

    except Exception as e:
        logger.error(f"❌ Error fetching/calc DK FP career avg (Combined): {e}")
        return pd.DataFrame()











'''def fetch_and_calculate_draftkings_fp(player_id: str, game_id: str, season: str, season_type: str = "Regular Season", timeout: int = 60, divide_by_gp: bool = False) -> pd.DataFrame:
    """
    Fetches PlayerGameLogs data and calculates DraftKings fantasy points for a specific player/game/season.

    Returns:
        pd.DataFrame — includes all player game stats and 'draftkings_fp' column.
    """
    from nba_api_fetch import fetch_dataset
    from nba_api.stats.endpoints import PlayerGameLogs

    def calculate_draftkings_fp(row, divide_by_gp=False):
        try:
            pts = row.get("pts", 0)
            reb = row.get("reb", 0)
            ast = row.get("ast", 0)
            stl = row.get("stl", 0)
            blk = row.get("blk", 0)
            tov = row.get("tov", 0)
            fg3m = row.get("fg3m", 0)
            gp = row.get("gp", 1)

            base_fp = (
                pts * 1.0 +
                reb * 1.25 +
                ast * 1.5 +
                stl * 2.0 +
                blk * 2.0 +
                fg3m * 0.5 +
                tov * -0.5
            )

            double_double_count = sum([
                int(pts >= 10),
                int(reb >= 10),
                int(ast >= 10),
                int(stl >= 10),
                int(blk >= 10)
            ])
            bonus = 3.0 if double_double_count >= 3 else 1.5 if double_double_count == 2 else 0.0

            total_fp = base_fp + bonus
            return total_fp / gp if divide_by_gp and gp > 0 else total_fp

        except Exception as e:
            logger.warning(f"❌ DraftKings FP error for row: {e}")
            return None

    try:
        df = fetch_dataset(
            PlayerGameLogs,
            dataset_index=0,
            player_id=player_id,
            season_nullable=season,
            season_type_nullable=season_type,
            timeout=timeout
        )

        df = df[df["GAME_ID"] == game_id]
        if df.empty:
            logger.warning(f"⚠️ No gamelog data for player {player_id} in game {game_id} ({season}, {season_type})")
            return pd.DataFrame()

        df.columns = df.columns.str.lower()
        df["gp"] = 1  # single-game context
        df["draftkings_fp"] = df.apply(lambda row: calculate_draftkings_fp(row, divide_by_gp), axis=1)
        return df

    except Exception as e:
        logger.error(f"❌ Error in fetch_and_calculate_draftkings_fp: {e}")
        return pd.DataFrame()'''
