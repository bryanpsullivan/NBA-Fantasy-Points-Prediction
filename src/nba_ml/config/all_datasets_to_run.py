datasets_to_run = [
    # --- Core Targets & Box Score Stats ---
        "fantasywidget_fantasywidgetresult",
        "playergamelogs_gamelogs",
        "boxscoretraditionalv2_playerstats",
        "boxscoreadvancedv2_playerstats", # ADDED net_rating
        "boxscorefourfactorsv2_playerstats",
        "boxscorehustlev2_playerstats",
        "boxscoremiscv2_playerstats",
        "boxscoreplayertrackv2_playerstats",
        "boxscorescoringv2_playerstats",
        "boxscoreusagev2_playerstats", 
        "boxscoredefensivestatsv2_playerstats",
        "boxscorematchupsv3_playerstats",

        ###"cumestatsplayer_gamebygamestats",
        ###"cumestatsplayer_totalplayerstats",

        "shotchartdetail_shotchartdetail", # ADDED vs team id and game event id
        "leagueseasonmatchups_seasonmatchups",
        "matchupsrollup_matchupsrollup",

        "playerdashboardbygeneralsplits_startingposition",

        # --- Player Dashboards & Splits ---
        "leaguedashplayerclutch_clutchstats",
        "playercareerstats_careertotalregularseason", # ADDED gs # may be tough to use since it is static career.
        "playercareerstats_seasontotalregularseason", # ADDED gs and standard age
        "playerprofilev2_seasonrankingsregularseason", # *** NOT WORKING?
        "playerprofilev2_seasonhighs", # *** NOT WORKING?
        "playerprofilev2_careerhighs", # *** NOT WORKING?
        "playerdashboardbyclutch_last30sec3point",
        "playerdashboardbyclutch_last30sec3point2",
        "playerdashboardbyclutch_last10sec3point",
        "playerdashboardbyclutch_last10sec3point2",
        "playerdashboardbyclutch_last1min5point",
        "playerdashboardbyclutch_last1minplusminus5point",
        "playerdashboardbyclutch_last3min5point",
        "playerdashboardbyclutch_last3minplusminus5point",
        "playerdashboardbyclutch_last5min5point",
        "playerdashboardbyclutch_last5minplusminus5point",
        "playerdashboardbygamesplits_byactualmargin",
        "playerdashboardbygamesplits_byhalf",
        "playerdashboardbygamesplits_byperiod",
        "playerdashboardbygamesplits_byscoremargin",
        "playerdashboardbygamesplits_overall",
        "playerdashboardbygeneralsplits_daysrest",
        "playerdashboardbygeneralsplits_location",
        "playerdashboardbygeneralsplits_month",
        "playerdashboardbygeneralsplits_prepostallstar",
        "playerdashboardbygeneralsplits_winslosses",

        "playerdashboardbylastngames_gamenumber",
        "playerdashboardbylastngames_last20",
        "playerdashboardbylastngames_last15",
        "playerdashboardbylastngames_last10",
        "playerdashboardbylastngames_last5",

        "playerfantasyprofile_lastngames", # either use this or last 5 and last 10. # ***UPDATE - Not working***

        ###"playerfantasyprofilebargraph_lastfivegamesavg", # same as last5 only per game averages

        "playerdashboardbyshootingsplits_assistedby",
        "playerdashboardbyshootingsplits_assistedshot",
        "playerdashboardbyshootingsplits_overall",
        "playerdashboardbyshootingsplits_shot5ft",
        "playerdashboardbyshootingsplits_shot8ft",
        "playerdashboardbyshootingsplits_shottype",
        "playerdashboardbyshootingsplits_shottypesummary",
        "playerdashboardbyshootingsplits_shotarea",
        "playerdashboardbyteamperformance_pointsagainst", # make sure seasons works
        "playerdashboardbyteamperformance_pointsscored",
        "playerdashboardbyteamperformance_scoredifferential",
        "playerdashboardbyyear_byyear", # here too

        # --- Player Tracking & Context ---
        "playerdashptreb_overall", # ADDED standard_team_id
        "playerdashptreb_numcontested",
        "playerdashptreb_shottype",
        "playerdashptreb_shotdistance",
        "playerdashptreb_rebdistance",
        "playerdashptshots_overall",
        "playerdashptshots_assistedshot",
        "playerdashptshots_shotclockrange",
        "playerdashptshots_dribblerange",
        "playerdashptshots_closedefdistrange",
        "playerdashptshots_touchtimerange",
        #"playerdashptshotdefend_defendingshots", ##### HAVEN'T FETCHED YET SINCE IT'S NOT WORKING ATM.
        ###"playerestimatedmetrics_estimatedmetrics", #*** Can fetch but don't use for training.***
        "playerfantasyprofile_opponent", # ***UPDATE - Not working***
        "playerindex_playerindex", # might be tricky to use since it is static data throughout a career.
        
        "playergamelog_gamelog",

        # --- League Dash & Fantasy ---
        "leaguedashplayerbiostats_biostats",
        "leaguedashplayerptshot_ptshots",
        "leaguedashplayershotlocations_shotlocations",
        "leaguedashplayerstats_playerstats",
        "leaguedashptdefend_ptdefend",
        "leaguehustlestatsplayer_hustlestatsplayer",
        "leagueleaders_leagueleaders",
        "infographicfanduelplayer_fanduelplayer",

        # --- Passing & Assisted By ---
        "playerdashptpass_passesreceived",
        "playerdashptpass_passesmade",

        # --- Player vs Player ---
            #"playervsplayer_overall",
            #"playervsplayer_onoffcourt",
            #"playervsplayer_shotdistanceoverall",
            #"playervsplayer_shotdistanceoncourt",
            #"playervsplayer_shotdistanceoffcourt",
            #"playervsplayer_shotareaoverall",
            #"playervsplayer_shotareaoncourt",
            #"playervsplayer_shotareaoffcourt",

        # --- Team-Level Player Performance ---
        "teamplayerdashboard_playersseasontotals",
        "teamplayeronoffdetails_playersoffcourt",
        "teamplayeronoffdetails_playersoncourt",
        "teamplayeronoffsummary_playersoncourt",
        "teamplayeronoffsummary_playersoffcourt",

        # --- Game Rotation Shifts ---
        "gamerotation_hometeam", # should i change to standard vs team id and stuff?
        "gamerotation_awayteam", # should i change to standard vs team id and stuff?

        # post season datasets
        "playerprofilev2_seasonrankingspostseason", 
        "playercareerstats_seasontotalpostseason", # ADDED gs and standard age
        "playercareerstats_careertotalpostseason"  # ADDED gs 
    ]


datasets_to_run = [
        "fantasywidget_fantasywidgetresult",
        "playergamelogs_gamelogs",
        "boxscoretraditionalv2_playerstats",
        "boxscoreadvancedv2_playerstats", # ADDED net_rating
        "boxscorefourfactorsv2_playerstats",
        "boxscorehustlev2_playerstats",
        "boxscoremiscv2_playerstats",
        "boxscoreplayertrackv2_playerstats",
        "boxscorescoringv2_playerstats",
        "boxscoreusagev2_playerstats", 
        "boxscoredefensivestatsv2_playerstats",
        "boxscorematchupsv3_playerstats",

        "playerdashboardbygeneralsplits_startingposition",

        "leaguedashplayerclutch_clutchstats",
        
        "playercareerstats_careertotalregularseason", # ADDED gs # may be tough to use since it is static career.
        "playercareerstats_seasontotalregularseason", # ADDED gs and standard age

        "playerprofilev2_seasonhighs", # *** NOT WORKING?
        "playerprofilev2_careerhighs", # *** NOT WORKING?

        "playerdashboardbygeneralsplits_daysrest",
        "playerdashboardbygeneralsplits_location",
        "playerdashboardbygeneralsplits_month",
        "playerdashboardbygeneralsplits_prepostallstar",

        "playerdashboardbylastngames_gamenumber",

        "playerfantasyprofile_lastngames", # either use this or last 5 and last 10. # ***UPDATE - Not working***

        ###"playerfantasyprofilebargraph_lastfivegamesavg", # same as last5 only per game averages

        "playerdashboardbyteamperformance_pointsagainst", # make sure seasons works
        "playerdashboardbyteamperformance_pointsscored",

        "playerdashboardbyyear_byyear", # here too

        # --- Player Tracking & Context ---
        "playerdashptreb_overall", # ADDED standard_team_id
        
        "playerdashptshots_overall",
        
        "playerfantasyprofile_opponent", # ***UPDATE - Not working***
        "playerindex_playerindex", # might be tricky to use since it is static data throughout a career.
        
        "playergamelog_gamelog",

        # --- League Dash & Fantasy ---
        "leaguedashplayerbiostats_biostats",
        "leaguedashplayerptshot_ptshots",
        "leaguedashplayershotlocations_shotlocations",
        "leaguedashplayerstats_playerstats",
        "leaguedashptdefend_ptdefend",
        "leaguehustlestatsplayer_hustlestatsplayer",
        "leagueleaders_leagueleaders",
        "infographicfanduelplayer_fanduelplayer",

        # --- Passing & Assisted By ---
        "playerdashptpass_passesreceived",
        "playerdashptpass_passesmade",

        # --- Player vs Player ---
            #"playervsplayer_overall",
            #"playervsplayer_onoffcourt",
            #"playervsplayer_shotdistanceoverall",
            #"playervsplayer_shotdistanceoncourt",
            #"playervsplayer_shotdistanceoffcourt",
            #"playervsplayer_shotareaoverall",
            #"playervsplayer_shotareaoncourt",
            #"playervsplayer_shotareaoffcourt",

        # --- Team-Level Player Performance ---
        "teamplayerdashboard_playersseasontotals",
        "teamplayeronoffdetails_playersoffcourt",
        "teamplayeronoffdetails_playersoncourt",
        "teamplayeronoffsummary_playersoncourt",
        "teamplayeronoffsummary_playersoffcourt",

        # --- Game Rotation Shifts ---
        "gamerotation_hometeam", # should i change to standard vs team id and stuff?
        "gamerotation_awayteam", # should i change to standard vs team id and stuff?

        # post season datasets
        #"playerprofilev2_seasonrankingspostseason", # NOT fetching many players
        "playercareerstats_seasontotalpostseason", # ADDED gs and standard age
        "playercareerstats_careertotalpostseason"  # ADDED gs
    ]