// Writes the reference file of a biome: what Minecraft itself says at points of its overworld, for bin/validate.
//   java -cp GAME Reference.java BIOME_IDS FOLDER...
// GAME: the jars that server.jar unpacks (make reference does both). BIOME_IDS: core/tools/biome_ids.txt. FOLDER: a biome's
// files; biome.hpp gives its number and height, the Makefile a known place. Writes FOLDER/tests/reference.csv.
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.regex.Pattern;
import net.minecraft.SharedConstants;
import net.minecraft.core.HolderLookup;
import net.minecraft.core.registries.Registries;
import net.minecraft.data.registries.VanillaRegistries;
import net.minecraft.server.Bootstrap;
import net.minecraft.world.level.biome.Climate;
import net.minecraft.world.level.biome.MultiNoiseBiomeSource;
import net.minecraft.world.level.biome.MultiNoiseBiomeSourceParameterLists;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.densityfunction.SamplerContext;

public class Reference {
    static final int BORDER = 7499996;                    // last quart used inside the world border
    static final int WORLDS = 20, WORLD_POINTS = 40;      // random worlds, anywhere in them
    static final int NEAR = 600;                          // near the known place: this many inside, outside and at edges
    static final int[] REACHES = {32, 128, 512, 2048};    // quarts around the known place

    // ---- the game
    static HolderLookup.Provider lookup;
    static MultiNoiseBiomeSource source;
    static final Map<String, Integer> ids = new HashMap<>();

    /** The overworld of one seed, at the quarts of one height. */
    static class World {
        final long seed;
        final int quartY;
        final Climate.Sampler sampler;

        World(long seed, int height) {
            this.seed = seed;
            quartY = height >> 2;
            var settings = lookup.lookupOrThrow(Registries.NOISE_SETTINGS).getOrThrow(NoiseGeneratorSettings.OVERWORLD);
            var random = RandomState.create(lookup.lookupOrThrow(Registries.NOISE), seed, settings.value());
            sampler = random.createClimateSampler(SamplerContext.EMPTY_UNCACHED);
        }

        /** For choosing points: at a tie its biome can depend on the lookups before it. */
        Point at(int x, int z) {
            var climate = sampler.sample(x, quartY, z);
            return new Point(seed, x, z, climate, biomeOf(climate));
        }
    }

    record Point(long seed, int x, int z, Climate.TargetPoint climate, int biome) {
        String row() {
            var c = climate;
            return String.join(",", "" + seed, "" + x, "" + z, "" + c.temperature(), "" + c.humidity(), "" + c.continentalness(),
                               "" + c.erosion(), "" + c.depth(), "" + c.weirdness(), "" + freshBiomeOf(c));
        }
    }

    static int biomeOf(Climate.TargetPoint climate) {
        return ids.get(source.getNoiseBiome(climate).unwrapKey().orElseThrow().identifier().getPath());
    }

    // The game's tree takes the last answer of the same thread as its first candidate, which can decide a tie. A new thread
    // has none, so that its answer depends on the climate alone. It takes 100 times as long.
    static int freshBiomeOf(Climate.TargetPoint climate) {
        var biome = new int[1];
        var thread = Thread.ofVirtual().start(() -> biome[0] = biomeOf(climate));
        try {
            thread.join();
        } catch (InterruptedException e) {
            throw new IllegalStateException(e);
        }
        return biome[0];
    }

    // ---- the points
    /** A point inside and one outside the biome, moved towards each other until they are neighbours. */
    static List<Point> edge(World world, int biome, Point inside, Point outside) {
        Point next = world.at(outside.x, inside.z);       // from here on the two differ along one axis only
        while (true) {
            if (next.biome == biome) inside = next;
            else outside = next;
            if (Math.abs(outside.x - inside.x) + Math.abs(outside.z - inside.z) <= 1) return List.of(inside, outside);
            next = world.at((inside.x + outside.x) / 2, (inside.z + outside.z) / 2);
        }
    }

    static List<Point> nearPoints(World world, int biome, int placeX, int placeZ, Random random) {
        List<Point> inside = new ArrayList<>(), outside = new ArrayList<>(), edges = new ArrayList<>();
        for (int tries = 0; tries < 40000 && (inside.size() < NEAR || outside.size() < NEAR); tries++) {
            int reach = REACHES[tries % REACHES.length];
            Point p = world.at(placeX + random.nextInt(-reach, reach + 1), placeZ + random.nextInt(-reach, reach + 1));
            List<Point> list = p.biome == biome ? inside : outside;
            if (list.size() < NEAR) list.add(p);
        }
        for (int i = 0; i < NEAR / 2 && !inside.isEmpty() && !outside.isEmpty(); i++)
            edges.addAll(edge(world, biome, inside.get(i % inside.size()), outside.get(random.nextInt(outside.size()))));
        List<Point> all = new ArrayList<>(inside);
        all.addAll(outside);
        all.addAll(edges);
        return all;
    }

    static String find(String text, String pattern, Path file) {
        var match = Pattern.compile(pattern, Pattern.MULTILINE).matcher(text);
        if (!match.find()) throw new IllegalStateException(file + " has no " + pattern);
        return match.group(1);
    }

    static void write(Path folder) throws IOException {
        Path header = folder.resolve("biome.hpp"), makefile = folder.resolve("Makefile");
        String biomeText = Files.readString(header);
        int biome = Integer.parseInt(find(biomeText, "\\bkId *= *(\\d+)", header));
        int height = Integer.parseInt(find(biomeText, "\\bkHeight *= *(-?\\d+)", header));
        String[] place = find(Files.readString(makefile), "^PLACE *:= *(.*)$", makefile).trim().split(" +");
        var random = new Random(93);

        List<String> rows = new ArrayList<>();
        rows.add("seed,x,z,temperature,humidity,continentalness,erosion,depth,weirdness,biome");
        for (int i = 0; i < WORLDS; i++) {
            var world = new World(random.nextLong(), height);
            for (int j = 0; j < WORLD_POINTS; j++)
                rows.add(world.at(random.nextInt(-BORDER, BORDER + 1), random.nextInt(-BORDER, BORDER + 1)).row());
        }
        var known = new World(Long.parseLong(place[0]), height);
        int placeX = Integer.parseInt(place[1]) >> 2, placeZ = Integer.parseInt(place[2]) >> 2;
        List<Point> near = nearPoints(known, biome, placeX, placeZ, random);
        for (Point p : near) rows.add(p.row());

        Files.createDirectories(folder.resolve("tests"));
        Files.write(folder.resolve("tests/reference.csv"), rows);
        System.out.println(folder + ": " + (rows.size() - 1) + " points, "
                           + near.stream().filter(p -> p.biome == biome).count() + " near the known place with the biome");
    }

    public static void main(String[] args) throws IOException {
        if (args.length < 2) throw new IllegalArgumentException("Reference BIOME_IDS FOLDER...");
        for (String line : Files.readAllLines(Path.of(args[0]))) {
            String[] parts = line.split(" ");
            ids.put(parts[1], Integer.parseInt(parts[0]));
        }
        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();
        lookup = VanillaRegistries.createWorldLookup();
        var preset = lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST)
                         .getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD);
        source = MultiNoiseBiomeSource.createFromPreset(preset);
        for (int i = 1; i < args.length; i++) write(Path.of(args[i]));
    }
}
