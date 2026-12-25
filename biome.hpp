#pragma once
// Deep dark: the numbers that core/ needs to find it. It wants low erosion (mountainous land) and high continentalness (far
// inland).
#include "settings.hpp"

namespace biome {

constexpr char kName[] = "deep dark";
constexpr int kId = 183;                                  // its number in core/tools/biome_ids.txt
constexpr int kHeight = -64;                              // Y of the measurement
constexpr double kStartSize = 50, kGoalSize = 131.9;      // million blocks^2

// ---- gate
constexpr ClimateNoise kNoise[2] = {
    {worldgen::Erosion, -1, kNarrow, .15f},
    {worldgen::Continentalness, .65f, kNarrow}};
constexpr ScoreTerm kScore[] = {
    {worldgen::Erosion, 0, -1.17f, -30.2f}, {worldgen::Continentalness, 0, -.35f, -11.4f}, {worldgen::Erosion, 1, -.13f, 0},
    {worldgen::Weirdness, 0, -.09f, 0}};
constexpr float kMinScore = -3.05f, kScorePass = .11f;
constexpr float kMinSpreadA = .089f, kMinSpreads = .189f, kMinSideA = .045f;
constexpr float kMinSideAAndSpreadB = .150f;
constexpr float kLowestAmplitude = .11f;                   // the pool raises the cut, usually to .12 or .13

// ---- one world
constexpr SiteRule kSite{.place = .35f, .low = .2f, .high = .4f, .reach = 6, .weight = 29, .smooth = true};
constexpr ShareAxis kAxis[3] = {
    {worldgen::Erosion, 2, 19, -.05f * 19, .05f, false},
    {worldgen::Continentalness, 3, 20, -.4f, .05f, false},
    {worldgen::Weirdness, 2, 12, 0, .08f, true}};
constexpr float kMinShare = .35f;                          // a higher one splits large patches at their thin links
constexpr SizeShares kSizes{.zone = .93, .coarse = .90, .step8 = .94, .step4 = .95, .candidate = .998, .log = .80};

}  // namespace biome
